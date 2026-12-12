"""Replay captured feedback and CAN encoding using native C and a fake bus."""

import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import runpy
import struct
import subprocess
import sys


AXES = ("right_hip_DM4", "right_knee_DM3", "right_wheel_M3508_3",
        "left_hip_DM1", "left_knee_DM2", "left_wheel_M3508_2")
DM = (True, True, False, True, True, False)
CAPS = (20., 20., 2., 20., 20., 2.)
Floats = ct.c_float * 6
Bytes = ct.c_uint8 * 8


class MotorFeedback(ct.Structure):
    _fields_ = [("raw", ct.c_uint16), ("counts", ct.c_int64), ("arm", ct.c_float),
                ("velocity", ct.c_float), ("current", ct.c_float), ("tick", ct.c_uint32),
                ("received", ct.c_uint32), ("temperature", ct.c_uint8),
                ("state", ct.c_uint8), ("position_lost", ct.c_bool)]


class MotorBank(ct.Structure):
    _fields_ = [("motor", MotorFeedback * 6), ("rejected", ct.c_uint32)]


def build(source, library):
    sources = ("motor_io", "algorithm/rl", "algorithm/model/model", "algorithm/model/getup_model")
    subprocess.run(["cc", "-std=c11", "-O2", "-shared", "-fPIC", "-Iuser", "-Iuser/algorithm",
                    *[f"user/{name}.c" for name in sources], "-lm", "-o", str(library)],
                   cwd=source, check=True)
    runtime = ct.CDLL(str(library))
    runtime.motor_encode.argtypes = [Floats, Bytes, Bytes]
    runtime.motor_receive.argtypes = [ct.POINTER(MotorBank), ct.c_uint16, Bytes, ct.c_uint, ct.c_uint32]
    runtime.rl_motor_to_joint.argtypes = [Floats, Floats, Floats, Floats]
    for name in ("motor_encode", "motor_receive", "rl_motor_to_joint"):
        getattr(runtime, name).restype = ct.c_bool
    return runtime


def encode(runtime, values):
    dm, dji = Bytes(), Bytes()
    valid = runtime.motor_encode(Floats(*values), dm, dji)
    return bool(valid), bytes(dm), bytes(dji)


def slots(runtime):
    ids = (ct.c_uint8 * 6).in_dll(runtime, "motor_id")
    result = []
    for i, (axis, cap, is_dm, motor_id) in enumerate(zip(AXES, CAPS, DM, ids)):
        zero = [0.] * 6
        signed_values = []
        for direction in (1, -1):
            zero[i] = direction * cap
            valid, dm, dji = encode(runtime, zero)
            groups = [struct.unpack("<hhhh", dm), struct.unpack(">hhhh", dji)]
            scaled = groups[0 if is_dm else 1][motor_id - 1]
            assert valid and scaled and sum(v != 0 for g in groups for v in g) == 1, axis
            signed_values.append(scaled)
        assert signed_values[0] == -signed_values[1], axis
        for invalid in (cap + .01, -cap - .01, float("nan"), float("inf")):
            zero[i] = invalid
            assert encode(runtime, zero) == (False, bytes(8), bytes(8)), axis
        result.append(dict(axis=axis, group="0x3FE" if is_dm else "0x200", slot=motor_id,
                           cap_motor_nm=cap, positive_cap_raw=signed_values[0]))
    return result


def replay_can(runtime, samples):
    submitted = [0, 0]
    matched = [0, 0]
    slot_mismatches = [[0] * 4, [0] * 4]
    peak = [0.] * 6
    for row in samples:
        if not row["submitted_mask"]:
            continue
        torque = row["limited_motor_nm"]
        peak = [max(a, abs(b)) for a, b in zip(peak, torque)]
        valid, dm, dji = encode(runtime, torque)
        assert valid, row["tick_ms"]
        for index, actual in enumerate((dm, dji)):
            if not (row["submitted_mask"] & (1 << index)):
                continue
            expected = bytes(row[("dm", "dji")[index]])
            submitted[index] += 1
            matched[index] += actual == expected
            for slot in range(4):
                offset = slot * 2
                slot_mismatches[index][slot] += actual[offset:offset+2] != expected[offset:offset+2]
    return dict(group_order=["0x3FE", "0x200"], submitted=submitted, bit_exact=matched,
                slot_mismatches=slot_mismatches, peak_limited_motor_nm=peak)


def replay_encoders(runtime, samples, config, recorded_config):
    bank = MotorBank()
    ids = (ct.c_uint8 * 6).in_dll(runtime, "motor_id")
    maximum = [0.] * 6
    direction = [math.copysign(1., axis["positive_cap_raw"]) for axis in config]
    recorded_direction = [math.copysign(1., axis["positive_cap_raw"]) for axis in recorded_config]
    initial = None
    first_leg_position = None
    for row in samples:
        for i, (raw, tick, feedback, is_dm, motor_id) in enumerate(zip(
                row["raw"], row["motor_tick"], row["motor_velocity"], DM, ids)):
            if bank.motor[i].received and tick == bank.motor[i].tick:
                continue
            unit = math.pi / 3000 if is_dm else 2 * math.pi / (60 * 15.88)
            velocity_word = round(feedback / (unit * recorded_direction[i]))
            can_id = (0x300 if is_dm else 0x200) + motor_id
            # Only encoder count and speed are available for this comparison.
            payload = Bytes.from_buffer_copy(struct.pack(">HhhBB", raw, velocity_word, 0, 25, 1))
            assert runtime.motor_receive(ct.byref(bank), can_id, payload, 8, tick)
            assert abs(bank.motor[i].velocity - feedback * direction[i] / recorded_direction[i]) < 1e-5
        q, qd = Floats(), Floats()
        assert runtime.rl_motor_to_joint(Floats(*(m.arm for m in bank.motor)),
                                         Floats(*(m.velocity for m in bank.motor)), q, qd)
        errors = [actual - expected for actual, expected in zip(q, row["q"])]
        if initial is None:
            initial = errors
            first_leg_position = dict(replayed=[q[i] for i in (0, 1, 3, 4)],
                                      captured=[row["q"][i] for i in (0, 1, 3, 4)])
        for i, error in enumerate(errors):
            maximum[i] = max(maximum[i], abs(error if DM[i] else error - initial[i]))
    return dict(samples=len(samples), max_joint_error_rad=maximum, first_leg_position=first_leg_position,
                wheel_comparison="relative to first captured sample; pre-capture wrap count unavailable",
                wheel_position_lost=[bank.motor[i].position_lost for i in (2, 5)],
                raw_velocity="reconstructed from recorded canonical feedback and archived directions")


def replay_imu(episode, coherent):
    by_tick = {row["tick"]: row for row in coherent}
    omega_error = 0.
    gravity_error = 0.
    pairs = 0
    for row in episode:
        frame = by_tick.get(row["tick_ms"])
        if frame is None:
            continue
        pairs += 1
        w, x, y, z = row["quaternion_wxyz"]
        gravity = [2 * (w*y - x*z), -2 * (y*z + w*x), 2 * (x*x + y*y) - 1]
        gravity_error = max(gravity_error, *(abs(a-b) for a, b in zip(gravity, frame["gravity"])))
        omega_error = max(omega_error, *(abs(a-b) for a, b in zip(row["omega_rad_s"], frame["omega"])))
    return dict(paired_ticks=pairs, gyro_max_error_rad_s=omega_error, gravity_max_error=gravity_error,
                raw_acceleration_and_filter_history_available=False)


def replay_s1(firmware, out):
    script = runpy.run_path(str(firmware / "tools/verify_host_stop_paths.py"))
    build_host, measure = script["build"], script["measure"]
    measure.__globals__["OUT"] = out
    fake_config = firmware / "build/host/supported_session_fake.h"
    exe = build_host("active_fake_bus", firmware, ["-include", str(fake_config)], out)
    result = {event: measure(exe, "active_control", event) for event in ("down", "late_down", "stale")}
    assert all(row["active_can_cutoff_in_deadline"] and row["cancel_count_delta"] > 0
               and not row["nonzero_after_middle_return"] and not row["enables_after_middle_return"]
               for row in result.values()), result
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--firmware", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    firmware, out = args.firmware.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(firmware / "tools"))
    from getup_field_adapter import replay_stop

    archived = firmware / "build/seated_supported_getup"
    runtimes = {name: build(source, out / f"{name}.so")
                for name, source in (("current", firmware), ("archived", archived))}
    config = {name: slots(runtime) for name, runtime in runtimes.items()}
    results = {}
    for trial in ("195423", "200319"):
        path = firmware / f"real_data_collection/supported_getup_field_20261119_{trial}"
        rows = json.loads((path / "episode.json").read_text())["samples"]
        results[trial] = {"episode_samples": len(rows), "can": {
            name: replay_can(runtime, rows) for name, runtime in runtimes.items()}}
        if trial == "200319":
            frames = json.loads((path / "coherent_trace/result.json").read_text())["samples"]
            results[trial]["encoder"] = {name: replay_encoders(runtime, frames, config[name], config["archived"])
                                         for name, runtime in runtimes.items()}
            results[trial]["imu"] = replay_imu(rows, frames)
    report = dict(physical_bus_access=False, axes=AXES, mapping=config, real_log_replays=results,
                  field_stop=replay_stop(firmware, out / "cache"), s1_synthetic=replay_s1(firmware, out))
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
