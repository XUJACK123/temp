"""Evaluate the H723 handoff conditions on batched simulated sensor samples."""
import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path

import torch

FORWARD_VELOCITY_GATE = os.environ.get("WHEELLEG_DISABLE_FORWARD_GATE") != "1"

GATE_LIMITS=dict(yaw_rate=.5,pitch_rate=.5,roll_rate=.5,forward_velocity=.08,pitch=.13962634,
                 roll=.13962634,leg_pose=.15,wheel_spread=.03,clearance=.02,confidence=.5)

class FirmwareReadiness:
    def __init__(self, header, device):
        source = Path(header).read_text(encoding="ascii")

        def floats(name):
            values = re.search(r"static const float "+name+r"\[\d+\] = \{([^}]+)", source).group(1)
            return torch.tensor([float.fromhex(v.strip().removesuffix("f")) for v in values.split(",") if v.strip()],
                                dtype=torch.float32, device=device)

        def constant(name):
            value = re.search(r"#define "+name+r" (\S+)", source).group(1)
            return float.fromhex(value.removesuffix("f"))

        self.rest = floats("rest")
        self.belly = floats("belly_points").reshape(-1, 3)
        self.offset = floats("geometry_offset").reshape(6, 3)
        self.rotation = floats("geometry_rotation").reshape(6, 3, 3)
        self.height = constant("HG_STAND_HEIGHT")
        self.radius = constant("HG_WHEEL_RADIUS")

    def __call__(self, samples, *, violations=False, margins=False, priority=None):
        quat = samples[:, :4]
        w, x, y, z = quat.unbind(1)
        up = torch.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), dim=1)
        q = samples[:, 4:10]
        wheel_heights = []
        for first in (0, 3):
            axis = up
            height = torch.zeros_like(w)
            for i in range(first, first+3):
                height = height + (axis*self.offset[i]).sum(1)
                if i < first+2:
                    a, b, c = (axis @ self.rotation[i]).unbind(1)
                    cos, sin = q[:, i].cos(), q[:, i].sin()
                    axis = torch.stack((a*cos+b*sin, -a*sin+b*cos, c), dim=1)
            wheel_heights.append(height)
        right, left = wheel_heights
        clearance = self.radius + (up @ self.belly.T).amin(1) - torch.minimum(right,left)
        legs = q[:, [0,1,3,4]] - self.rest[[0,1,3,4]]
        hips = torch.remainder(legs[:, [0,2]] + math.pi, 2*math.pi) - math.pi
        leg_error = torch.maximum(hips.abs().amax(1), legs[:, [1,3]].abs().amax(1))
        if margins or priority is not None:
            margin = {
                "roll_rate": .5-samples[:,10].abs(), "pitch_rate": .5-samples[:,11].abs(),
                "yaw_rate": .5-samples[:,12].abs(), "forward_velocity": .08-samples[:,13].abs(),
                "roll": .13962634-torch.atan2(up[:,1],up[:,2]).abs(),
                "pitch": .13962634-torch.asin(up[:,0].clamp(-1,1)).abs(),
                "wheel_spread": .03-(left-right).abs(), "clearance": .02-(clearance-self.height).abs(),
                "leg_pose": .15-leg_error, "confidence": samples[:,14]-.5,
            }
            if margins:
                return margin
        tests = {
            "active_valid": (samples[:,15:] != 0).all(1) & q.isfinite().all(1) &
                            ((quat.square().sum(1)-1).abs() <= .02),
            "confidence": samples[:,14] >= .5,
            "forward_velocity": samples[:,13].abs() <= .08 if FORWARD_VELOCITY_GATE
                                else torch.ones_like(samples[:,13], dtype=torch.bool),
            "roll_rate": samples[:,10].abs() <= .5,
            "pitch_rate": samples[:,11].abs() <= .5,
            "yaw_rate": samples[:,12].abs() <= .5,
            "roll": torch.atan2(up[:,1],up[:,2]).abs() <= .13962634,
            "pitch": torch.asin(up[:,0].clamp(-1,1)).abs() <= .13962634,
            "wheel_spread": (left-right).abs() <= .03,
            "clearance": (clearance-self.height).abs() <= .02,
            "leg_pose": leg_error <= .15,
        }
        if violations:
            return {name: ~passed for name,passed in tests.items()}
        ready=torch.stack(tuple(tests.values()),dim=1).all(1)
        return ready if priority is None else (ready, margin[priority])


def validate(root, names):
    guard = FirmwareReadiness(root/"branch_reader/generated/history_getup_model.h", "cuda")
    reader = root/"branch_reader/replay_startup_samples"
    stats = {}
    for name in names:
        samples = torch.load(root/name/"motor_samples.pt", weights_only=True)
        frames = samples.reshape(-1,18).contiguous()
        original = subprocess.run([str(reader), "--ready-stream"], input=frames.numpy().tobytes(),
                                  capture_output=True, check=True).stdout
        expected = torch.frombuffer(bytearray(original), dtype=torch.uint8).bool()
        result = torch.cat([guard(batch.cuda()).cpu() for batch in frames.split(16384)])
        if len(expected) != len(result):
            raise RuntimeError("Firmware returned the wrong number of samples")
        valid = (frames[:,16:] != 0).all(1)
        stats[name] = dict(samples=len(result), active=int(valid.sum()), ready=int(expected.sum()),
                           disagreements=int((result != expected).sum()))
    print(json.dumps(stats,indent=2))
    (root/"gpu_readiness_parity.json").write_text(json.dumps(stats,indent=2)+"\n")
    if any(v["disagreements"] for v in stats.values()):
        raise ValueError("Board and GPU readiness decisions differ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("names",nargs="+")
    args = ap.parse_args()
    validate(args.root, args.names)
