"""Replay two measured inputs through the training physics backend with the policy disconnected."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

from calibrate_seated_field import CHECK, FIT, dataset, read, seated, sha
from calibrate_rear_recontact import history
from portable_wheelleg import Plant, MotorResponse, WarpBackend


def belly_regions(sim):
    """Sum floor normals over the same longitudinal regions as the CPU contact replay."""
    c = sim.contacts
    world = c.worlds.long().clamp(0, sim.num_envs - 1)
    a,b = c.geoms.unbind(-1)
    other = torch.where(a == c.floor, b, a).long().clamp(0, len(c.geom_body) - 1)
    base = sim.mj.body("base_link").id
    valid = ((c.slots < c.total[0]) & (c.address >= 0) & ((a == c.floor) | (b == c.floor))
             & (c.geom_body[other] == base))
    point = wp.to_torch(sim.data.contact.pos)
    x_axis = wp.to_torch(sim.data.xmat)[world,base,:,0]
    x = ((point - sim.xpos[world,base]) * x_axis).sum(1)
    region = torch.where(x <= -.06, 0, torch.where(x >= .06, 1, 2))
    values = c.force[world,c.address.long().clamp(0,c.force.shape[1]-1)].clamp_min(0)
    out = torch.zeros(sim.num_envs*3, device=sim.device)
    return out.index_add_(0,3*world+region,torch.where(valid, values, 0.)).reshape(-1,3)


def touchdown(times, forces, threshold):
    off = forces.sum(axis=1) <= threshold
    edges = np.flatnonzero(np.diff(np.r_[False,off,False].astype(int))).reshape(-1,2)
    for first, end in edges:
        if first == 0 or end >= len(times) or times[end]-times[first] < 5:
            continue
        return dict(time_ms=float(times[end]), off_ms=float(times[end]-times[first]),
                    region=[s for s,f in zip(("rear","front","middle"),forces[end]) if f>threshold],
                    vertical_N=forces[end].tolist())
    return None


def replay(bundle):
    sessions = {FIT: history(), CHECK: dataset(CHECK)}
    trials = [(session, mode) for session in sessions for mode in ("feedback", "command")]
    sim = WarpBackend()
    sim.model = bundle["models"]["nominal"]
    sim._create_backend(len(trials), "cuda:0")
    device = sim.device
    plant = Plant(sim.model, bundle["calibration"], device)
    modes = torch.tensor([mode == "command" for _, mode in trials], device=device)[:, None]
    response = MotorResponse(bundle["motor_response"], len(trials), .002, device)
    q0 = np.stack([seated(sim.mj, sessions[key][0]).qpos.copy() for key, _ in trials])
    assert abs(sim.mj.opt.timestep * 4 - .002) < 1e-12
    zero = torch.zeros((len(trials), 6), device=device)
    scale = torch.as_tensor(bundle["nominal_nm_per_feedback_amp"], device=device)
    # Compile the solver before capture. Restore every trial to its measured start.
    with wp.ScopedStream(sim.stream):
        mjw.step(sim.wmodel, sim.data)
        with wp.ScopedCapture(stream=sim.stream) as cap:
            for _ in range(4):
                mjw.step(sim.wmodel, sim.data)
        with wp.ScopedCapture(stream=sim.stream) as single:
            mjw.step(sim.wmodel, sim.data)
    sim.qpos.copy_(torch.as_tensor(q0, device=device))
    sim.qvel.zero_()
    sim.qfrc.zero_()
    sim.warmstart.zero_()
    with wp.ScopedStream(sim.stream):
        mjw.forward(sim.wmodel, sim.data)

    loads = []
    times = []
    def advance(drive, ms=None):
        force, _ = plant.effort(sim.qpos[:, 7:], sim.qvel[:, 6:], drive)
        sim.qfrc[:, 6:].copy_(force)
        if ms is not None and 500 <= ms < 700:
            for sub in range(4):
                wp.capture_launch(single.graph, stream=sim.stream)
                loads.append(belly_regions(sim))
                times.append(ms+sub*.5)
        else:
            wp.capture_launch(cap.graph, stream=sim.stream)

    for _ in range(510):
        advance(zero)
    length = max(len(rows) for _, rows in sessions.values())
    def inputs(key):
        values = [[sessions[s][1][min(i, len(sessions[s][1]) - 1)][key] for s, _ in trials]
                  for i in range(length)]
        return torch.tensor(values, device=device, dtype=torch.float32)
    current, command = inputs("feedback"), inputs("torque")
    drive = zero
    states = []
    for i in range(length):
        q = sim.qpos[:, 3:7]
        pitch = (2 * (q[:, 0]*q[:, 2] - q[:, 1]*q[:, 3])).clamp(-1, 1).asin().rad2deg()
        knees = plant.encoder_positions(sim.qpos[:, 7:], drive)[:, [1, 4]].rad2deg()
        states.append(torch.cat((pitch[:, None], sim.qvel[:, [4, 8, 11]], knees), dim=1))
        if i + 1 < length:
            drive = torch.where(modes, response.update(command[i]), current[i] * scale)
            advance(drive, i*2)
    states = torch.stack(states).cpu().numpy()
    sim.close()
    contact = torch.stack(loads).cpu().numpy()
    result = {}
    for j, (sid, mode) in enumerate(trials):
        rows = sessions[sid][1]
        metrics, sim_trace, real = summarize(states[:len(rows), j], rows)
        if (len(rows)-1)*2 >= times[-1]:
            metrics["first_return_after_5ms_unloaded"] = {
                str(t): touchdown(times, contact[:, j], t) for t in (1,5,10)}
        result[sid + "_" + mode] = metrics, sim_trace, real
    return result


def summarize(trace, rows):
    measured = np.array([[np.degrees(np.arcsin(np.clip(r["gravity"][0], -1, 1))),
                          r["omega"][1], r["qd"][2], r["qd"][5],
                          *np.degrees(np.array(r["q"])[[1, 4]])] for r in rows])
    if not np.isfinite(trace).all():
        raise ValueError("Nonfinite GPU replay")
    ms = np.arange(len(rows))*2
    pre = ms <= 600
    peak = np.argmax(trace[pre, 0])
    actual_peak = np.argmax(measured[pre, 0])
    result = dict(available_ms=int(ms[-1]), pitch_start_sim_real=[float(trace[0, 0]), measured[0, 0]],
                  pitch_swing_sim_real_deg=[float(trace[peak, 0]-trace[0, 0]), measured[actual_peak, 0]-measured[0, 0]],
                  peak_ms_sim_real=[int(ms[peak]), int(ms[actual_peak])],
                  pre600_pitch_rmse_deg=float(np.mean((trace[pre, 0]-measured[pre, 0])**2)**.5),
                  pre600_wheel_rmse_rad_s=np.mean((trace[pre, 2:4]-measured[pre, 2:4])**2,axis=0)**.5)
    result["pre600_wheel_rmse_rad_s"] = result["pre600_wheel_rmse_rad_s"].tolist()
    for t in (600, 616):
        if t <= ms[-1]:
            j = t//2
            result[f"at_{t}ms"] = dict(sim=trace[j].tolist(), real=measured[j].tolist())
    if ms[-1] >= 600:
        high = (ms>=400) & pre
        result["knee_span_400_600_deg"] = dict(sim=np.ptp(trace[high, 4:],axis=0).tolist(),
                                                real=np.ptp(measured[high, 4:],axis=0).tolist())
    return result, trace, measured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    # CUDA graph capture needs a non-default stream shared by Warp and Torch.
    with torch.cuda.stream(torch.cuda.Stream()):
        results = replay(read(args.bundle))
    args.out.mkdir(parents=True, exist_ok=True)
    for label, (_, sim, measured) in results.items():
        np.savez_compressed(args.out / (label + ".npz"), ms=np.arange(len(sim))*2, sim=sim, measured=measured,
                            columns=["pitch_deg","pitch_rate_rad_s","wheel_R_rad_s","wheel_L_rad_s","knee_R_deg","knee_L_deg"])
    report = dict(bundle_sha256=sha(args.bundle), settle_ms=1020, physics_step_ms=.5, motor_interval_ms=2,
                  model="nominal, no training perturbations", results={k:v[0] for k,v in results.items()})
    (args.out / "gpu_field_replay.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
