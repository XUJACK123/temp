"""Batched equivalent linkage and gas-spring model for the PhysX replay."""
from copy import deepcopy
import math

import numpy as np
import torch


INSTALLATION_LENGTHS_M = (.228, .230, .240, .250)


def spring_installation_model(base, free_length, stroke):
    """Intersect the existing knee ranges with one axial travel hypothesis."""
    model = deepcopy(base)
    model["spring_overrides"] = {"free_pin_distance_m": free_length}
    for joint, table in zip((1, 4), model["springs"], strict=True):
        lo, hi = model["joints"][joint]["range"]
        length = np.asarray(table["geometry"])[:, 0]
        q = table["q_min"] + table["q_step"] * np.arange(len(length))
        if not (np.all(np.diff(length) > 0.) or np.all(np.diff(length) < 0.)):
            raise ValueError("Expected a monotone spring length on the active knee branch")
        order = np.argsort(length)
        travel = np.sort(np.interp([free_length - stroke, free_length], length[order], q[order]))
        adjusted = [max(lo, float(travel[0])), min(hi, float(travel[1]))]
        if adjusted[0] >= adjusted[1]:
            raise ValueError("Spring travel does not intersect the knee range")
        model["joints"][joint]["range"] = adjusted
    return model


class Plant:
    def __init__(self, model, calibration, device):
        self.ratio = model["linkage_ratio"]
        self.config = calibration["spring"] | model.get("spring_overrides", {})
        self.timestep = model["pd_dt_s"]
        self.knees = [1, 4]
        self.sign = torch.tensor([1., -1.], device=device)
        self.damping = torch.tensor([j["damping"] for j in model["joints"]], device=device)
        self.friction = torch.tensor([j["friction_loss"] for j in model["joints"]], device=device)
        self.tables = [torch.tensor(s["geometry"], device=device) for s in model["springs"]]
        self.minimum, self.spacing = (
            torch.tensor([s[key] for s in model["springs"]], device=device)
            for key in ("q_min", "q_step")
        )
        curve = self.config["curve"]
        self.compression = torch.tensor(curve["compression_m"], device=device)
        self.elastic = torch.tensor(curve["force_n"], device=device)
        self.stop = model.get("knee_stop")
        if self.stop is not None:
            self.stop_threshold = torch.as_tensor(self.stop["signed_threshold_rad"], device=device)
        self.contact = model.get("knee_contact")
        if self.contact is not None:
            if self.stop is not None:
                raise ValueError("Use one compliant knee contact model at a time")
            self.contact_threshold = torch.as_tensor(self.contact["signed_threshold_rad"], device=device)
        encoder = model.get("encoder_deflection_rad_per_nm")
        if encoder is not None and (len(encoder) != 6 or any(not math.isfinite(x) or x < 0 for x in encoder)
                                    or encoder[2] != 0. or encoder[5] != 0.):
            raise ValueError("Expected nonnegative encoder deflections for the four leg motor axes")
        self.encoder_deflection = torch.tensor(encoder, device=device) if encoder is not None else None

    def linkage(self, q):
        beta = self.sign * q[..., self.knees] + math.pi / 2
        angle = torch.atan2(beta.sin(), self.ratio + beta.cos())
        derivative = .5 + self.ratio * angle.cos() / (
            2 * (1 - (self.ratio * angle.sin()).square()).clamp_min(1e-10).sqrt())
        return derivative

    def encoder_positions(self, q, motor):
        """Model load-dependent motor-side deflection before the firmware's joint mapping."""
        if self.encoder_deflection is None:
            return q
        hips = [0, 3]
        bend = self.sign * q[..., self.knees] + math.pi / 2
        half = torch.atan2(bend.sin(), self.ratio + bend.cos())
        shift = motor * self.encoder_deflection
        moved = half + .5 * (shift[..., self.knees] - shift[..., hips])
        measured = q.clone()
        measured[..., hips] += self.sign * shift[..., hips]
        measured[..., self.knees] = self.sign * (moved + torch.asin(self.ratio * moved.sin()) - math.pi / 2)
        return measured

    def spring(self, q, qd):
        lookup = (q[..., self.knees] - self.minimum) / self.spacing
        out_of_table = (lookup < 0) | (lookup > self.tables[0].shape[0] - 1)
        geom = []
        for i, table in enumerate(self.tables):
            x = lookup[:, i].clamp(0, table.shape[0] - 1)
            lo = x.long().clamp_max(table.shape[0] - 2)
            geom.append(torch.lerp(table[lo], table[lo + 1], (x - lo)[:, None]))
        lengths, derivatives = torch.stack(geom, dim=1).unbind(-1)
        compression = self.config["free_pin_distance_m"] - lengths
        x = compression.clamp(self.compression[0], self.compression[-1])
        hi = torch.searchsorted(self.compression, x.contiguous()).clamp(1, len(self.compression) - 1)
        lo = hi - 1
        elastic = torch.lerp(self.elastic[lo], self.elastic[hi],
                            (x - self.compression[lo]) / (self.compression[hi] - self.compression[lo]))
        rate = derivatives * qd[..., self.knees]
        force = (elastic - self.config["seal_friction_n"] * (rate / self.config["friction_smoothing_m_s"]).tanh()
                 - self.config["viscous_damping_ns_m"] * rate).clamp_min(0)
        exceeded = out_of_table | (compression < -1e-4) | (compression > self.config["stroke_m"] + 1e-4)
        return derivatives * force, exceeded.any(dim=-1)

    def effort(self, q, qd, motor, *, include_spring=True, spring_scale=1.):
        effort = motor.clone()
        effort[..., [0, 3]] = self.sign * (motor[..., [0, 3]] + motor[..., self.knees])
        spring, exceeded = self.spring(q, qd)
        if not include_spring:
            spring = torch.zeros_like(spring)
        effort[..., self.knees] = self.sign * motor[..., self.knees] / self.linkage(q) + spring * spring_scale
        if self.stop is not None:
            extension = self.sign * q[..., self.knees]
            speed = self.sign * qd[..., self.knees]
            depth = extension - self.stop_threshold
            resisting = (self.stop["stiffness_nm_rad"] * depth
                         + self.stop["damping_nm_s_rad"] * speed).clamp_min(0.)
            effort[..., self.knees] -= self.sign * torch.where(depth > 0., resisting, 0.)
        if self.contact is not None:
            speed = self.sign * qd[..., self.knees]
            depth = self.sign * q[..., self.knees] - self.contact_threshold
            normal_arm = self.contact["normal_arm_m"]
            tangent_arm = self.contact["tangent_arm_m"]
            normal = (self.contact["normal_stiffness_n_m"] * normal_arm * depth
                      + self.contact["normal_damping_ns_m"] * normal_arm * speed).clamp_min(0.)
            normal = torch.where(depth > 0., normal, 0.)
            slip = tangent_arm * speed
            friction = self.contact["friction"] * normal * (slip / .001).tanh()
            effort[..., self.knees] -= self.sign * (normal_arm * normal + tangent_arm * friction)
        # PhysX's joint friction parameter is dimensionless. The identified
        # MuJoCo viscous and Coulomb terms are carried as equivalent effort.
        effort -= self.damping * qd + self.friction * (qd / .03).tanh()
        return effort, exceeded


class MotorResponse:
    """Motor-input response at the same cadence as the submitted CAN effort."""

    def __init__(self, profile, num_envs, dt, device):
        delays = profile["delay_steps"]
        constants = profile["time_constant_s"]
        if (len(delays) != 6 or len(constants) != 6 or any(type(d) is not int or d < 0 for d in delays)
                or any(not math.isfinite(t) or t < 0 for t in constants)):
            raise ValueError("Expected six valid motor-response channels")
        self.slots = max(delays) + 1
        self.delay = torch.tensor(delays, dtype=torch.long, device=device)
        self.channels = torch.arange(6, device=device)
        self.decay = torch.tensor([math.exp(-dt / t) if t else 0. for t in constants], device=device)
        self.buffer = torch.zeros(self.slots, num_envs, 6, device=device)
        self.value = torch.zeros_like(self.buffer[0])
        self.cursor = 0

    def update(self, command):
        self.buffer[self.cursor].copy_(command)
        history = (self.cursor - self.delay) % self.slots
        delayed = self.buffer[history, :, self.channels].T
        self.value.lerp_(delayed, 1. - self.decay)
        self.cursor = (self.cursor + 1) % self.slots
        return self.value

    def reset(self, env_ids):
        self.buffer[:, env_ids] = 0.
        self.value[env_ids] = 0.

