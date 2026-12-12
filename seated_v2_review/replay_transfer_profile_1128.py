"""Export and replay the fixed cross-date candidate without repeating parameter selection."""
import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from calibrate_supported_knee import AXES, audit, digest, load_dense, replay
from contact_replay import Plant
from register_support_camera_1128 import OUT
from test_transfer_wheel_losses_1128 import passive
from validate_transfer_inertia_1128 import coherent_old


DEFAULT = OUT / "cross_date_replay_profile.json"


def export(path):
    import isolate_bilateral_release_1128 as iso
    from check_support_transfer_1128 import configure
    from test_transfer_wheel_losses_1128 import plant

    configure()
    screen = json.loads((OUT / "quadrant_wheel_loss_transfer.json").read_bytes())
    case = screen["choices"]["best"]["case"]
    with plant(case) as model:
        profile = dict(schema=1, source_v2_sha256=digest(audit.MODEL), model=model,
                       active_case=case, fitted_trace_sha256=screen["fit_hash"],
                       knee_centres_rad=(iso.ANCHORS + np.radians([1., -3.])).tolist(),
                       knee_width_rad=float(np.radians(2.5)), knee_peaks_nm=[16., 0.],
                       wheel_efficiency=case[-1])
    path.write_text(json.dumps(profile, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def load_profile(profile):
    if profile["schema"] != 1:
        raise ValueError("Unsupported profile schema")
    previous = Plant.effort
    def effort(self, q, velocity, motor, **kwargs):
        torque, bad = previous(self, q, velocity, motor, **kwargs)
        separation = -self.sign * q[:, self.knees] - q.new_tensor(profile["knee_centres_rad"])
        distribution = torch.exp(-0.5 * (separation / profile["knee_width_rad"])**2)
        torque[:, self.knees] += self.sign * q.new_tensor(profile["knee_peaks_nm"]) * distribution
        return torque, bad
    with patch.object(Plant, "effort", effort), passive(profile["wheel_efficiency"]):
        yield profile["model"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=DEFAULT)
    p.add_argument("--export", action="store_true", help="Rebuild profile from calibration records")
    p.add_argument("--trial", choices=("222642", "223449", "152653"), default="223449")
    p.add_argument("--input", choices=("current", "command"), default="current")
    args = p.parse_args()
    if args.export:
        export(args.profile)
    payload = args.profile.read_bytes()
    profile = json.loads(payload)
    hw = coherent_old() if args.trial == "152653" else load_dense(args.trial)
    with load_profile(profile) as b:
        sim = replay(b, hw, feedback=args.input == "current")
    q = np.degrees(sim["q"] - sim["q"][199])
    pitch = sim["pitch"]
    actual = np.degrees(hw["q"] - hw["q"][199])
    end = min(744, int(hw["ms"][-1]))
    idx = int(np.flatnonzero(hw["ms"] == end)[0])
    if args.trial == "223449":
        if args.input == "current":
            with np.load(OUT / "verified_transfer_traces.npz") as saved:
                np.testing.assert_allclose(np.c_[q, pitch], saved["cross_date"], atol=0.0001, rtol=0)
        else:
            native = json.loads((OUT / "transfer_command_response.json").read_bytes())
            expected = native["results"]["long_27"]["original"]["native_at744_deg"]
            np.testing.assert_allclose(q[idx], expected, atol=0.0001, rtol=0)
    err = (q-q[0]) - (actual-actual[0])
    print(json.dumps(dict(trial=args.trial, input=args.input, profile_sha256=hashlib.sha256(payload).hexdigest(),
                          run_sha256=hw["trace_sha"], order=AXES, window_ms=[398,end],
                          observed_deg=actual[idx].round(3).tolist(), simulated_deg=q[idx].astype(float).round(3).tolist(),
                          full_rms_deg=np.sqrt((err**2).mean(0)).round(3).tolist(),
                          pitch_rms_deg=round(float(np.sqrt(np.mean((pitch-hw["pitch"])**2))),3)),
                     indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
