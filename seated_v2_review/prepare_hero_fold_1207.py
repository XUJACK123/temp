"""Build measured contraction references and fit CAN response on disjoint trials."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

MOTORS = ("LF", "LB", "RF", "RB", "LW", "RW")
DIRECTION = np.array([1, 1, -1, -1, -1, 1])
JOINT_UNIT = 1.261575 * 41.0447612 / 16384
WHEEL_UNIT = 0.3 / (3591.0 / 187) * (46 * 77) / (14 * 17) * 20 / 16384
UNITS = np.array([JOINT_UNIT] * 4 + [WHEEL_UNIT] * 2)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def matrix(records, columns):
    return np.array([[float(row[key]) for key in columns] for row in records])


def capture(path):
    control = rows(path / "control_imu_legs.csv")
    motor = rows(path / "six_motor_can.csv")
    sequence = [int(row["sequence"]) for row in control]
    if len(control) * 6 != len(motor):
        raise ValueError(f"Incomplete six-channel capture: {path}")
    for tick, group in enumerate(zip(*[iter(motor)] * 6)):
        if tuple(row["motor"] for row in group) != MOTORS:
            raise ValueError(f"Unexpected motor order: {path}")
        if any(int(row["sequence"]) != sequence[tick] for row in group):
            raise ValueError(f"Control and CAN sequence mismatch: {path}")
    motor_columns = ("tx_can_value", "controller_feedback_torque_Nm", "axis_angle_rad",
                     "axis_rate_rad_s", "tx_sof_aligned_us", "rx_sof_aligned_us",
                     "request_to_motor_Nm", "feedback_torque_from_payload_Nm")
    values = matrix(motor, motor_columns).reshape(-1, 6, len(motor_columns))
    cmd = values[..., 0] * DIRECTION * UNITS
    matching = np.array([row["startup_stage"] in ("rotate", "contract") for row in control])
    if np.max(np.abs(cmd[matching] - values[matching, :, 6])) > .02:
        raise ValueError(f"CAN scaling disagrees with recorded limit output: {path}")
    angles = np.unwrap(values[..., 2], axis=0)
    first = int(np.flatnonzero(np.abs(cmd[:, :4]).max(1) > .25)[0])
    time = matrix(control, ["t_ms"])[:, 0] - float(control[first]["t_ms"])
    stage = np.array([row["startup_stage"] for row in control])
    contract = int(np.flatnonzero((stage == "contract") & (time >= 0))[0])
    balance = int(np.flatnonzero((stage == "balance") & (time >= 0))[0])
    leg = matrix(control, ("left_leg_length", "right_leg_length"))
    theta = np.unwrap(matrix(control, ("left_leg_angle", "right_leg_angle")), axis=0)
    imu = matrix(control, ("roll_rad", "pitch_rad", "yaw_rad", "roll_rate_rad_s",
                          "pitch_rate_rad_s", "yaw_rate_rad_s"))
    # Firmware: axle vector = length * [cos(Q0), -sin(Q0)] in the sagittal plane.
    local = np.stack((-leg * np.sin(theta), -leg * np.cos(theta)), axis=-1)
    fit = time <= time[balance] + 30.
    tx = values[..., 4] - values[first, 0, 4]
    rx = values[..., 5] - values[first, 0, 4]
    return dict(path=str(path), time=time[fit], cmd=cmd[fit], current_torque=values[fit, :, 1],
                wire_torque=values[fit, :, 7],
                tx_us=tx[fit], rx_us=rx[fit], axis=angles[fit], axis_rate=values[fit, :, 3],
                leg=leg[fit], theta=theta[fit], local=local[fit], imu=imu[fit],
                contract_ms=float(time[contract]), balance_ms=float(time[balance]))


def delayed_inputs(run, channel, delay):
    # Use hardware send/receive timestamps. Repeated reported feedback frames
    # contribute only once even when the control loop reads them twice.
    rx = run["rx_us"][:, channel]
    tx = run["tx_us"][:, channel]
    cmd = run["cmd"][:, channel]
    index = np.searchsorted(tx, rx - delay * 1000., side="right") - 1
    return cmd[index.clip(0)]


def response(x, time_us, gain, tau):
    y = np.zeros_like(x)
    for i in range(1, len(x)):
        dt = max(0., (time_us[i] - time_us[i-1]) / 1000.)
        alpha = 1. - math.exp(-dt / tau) if tau > 0. else float(dt > 0.)
        y[i] = y[i-1] + alpha * (gain * x[i] - y[i-1])
    return y


def response_fit(train, held):
    out = {}
    for channel, name in enumerate(MOTORS):
        def build(runs, delay, tau):
            a, b = [], []
            for run in runs:
                rx = run["rx_us"][:, channel]
                fresh = np.r_[True, np.diff(rx) > 0.]
                take = fresh & (run["time"] >= -10) & (run["time"] <= run["balance_ms"])
                model = response(delayed_inputs(run, channel, delay), rx, 1., tau)
                a.append(model[take])
                b.append(run["current_torque"][take, channel])
            return np.concatenate(a), np.concatenate(b)

        choices = []
        for delay in (0., 1., 2., 3., 4., 6., 8., 10.):
            for tau in (0., 1., 2., 3., 4., 6., 8., 12., 16., 22.):
                x, y = build(train, delay, tau)
                gain = float(np.clip(x @ y / max(x @ x, 1.e-9), .65, 1.35))
                mse = float(np.mean((gain * x - y) ** 2))
                choices.append((mse, delay, tau, gain))
        mse, delay, tau, gain = min(choices)
        x0, y0 = build(held, 0., 0.)
        x, y = build(held, delay, tau)
        out[name] = dict(delay_ms=delay, response_tau_ms=tau, gain=gain,
                         train_rmse_nm=math.sqrt(mse),
                         held_raw_rmse_nm=float(np.sqrt(np.mean((x0-y0)**2))),
                         held_fit_rmse_nm=float(np.sqrt(np.mean((gain*x-y)**2))))
    return out


def describe(run):
    at = np.searchsorted(run["time"], [0., run["contract_ms"], run["balance_ms"]])
    e = run["local"][at]
    return dict(path=run["path"], contract_ms=run["contract_ms"], balance_ms=run["balance_ms"],
                start_pitch_deg=float(np.degrees(run["imu"][at[0], 1])),
                leg_mm=np.round(run["leg"][at] * 1000, 2).tolist(),
                axle_xz_mm=np.round(e * 1000, 2).tolist(),
                reference_rows=len(run["time"]),
                actual_tx_period_ms=statistics.median(np.diff(run["tx_us"][:, 0])) / 1000.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    train = [capture(path) for path in sorted(next(a.source.glob("*225156")).glob("run_*"))]
    held = [capture(path) for path in sorted(next(a.source.glob("*225902")).glob("run_*"))]
    video = capture(next(a.source.glob("*224530")))
    all_runs = [*train, *held, video]
    report = dict(train=[describe(r) for r in train], held=[describe(r) for r in held],
                  left_video_case=describe(video), can_response=response_fit([r for i, r in enumerate(train) if i != 1], held),
                  wheel_vector_units="m, longitudinal, up; from virtual hip to axle",
                  channels=list(MOTORS))
    (a.output / "measured_prefix.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    array_keys = [key for key in train[0] if isinstance(train[0][key], np.ndarray)]
    np.savez_compressed(a.output / "measured_prefix.npz",
                        **{f"run{i:02d}_{k}": r[k] for i, r in enumerate(all_runs) for k in array_keys})
    print(json.dumps({k: report[k] for k in ("can_response", "left_video_case")}, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main()


