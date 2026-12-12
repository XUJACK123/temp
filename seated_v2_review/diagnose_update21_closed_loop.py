"""Compare H723 and training torque-history inputs with the frozen C controller."""
import argparse
import ctypes
import hashlib
import json
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT = Path("/mnt/d/robomaster_material/electric_contol/zhongzhuang")
FIRMWARE = PROJECT / "ref_document/chassis_ref_new"
BUNDLE = HERE / "deployment_update21"
REPLAY = PROJECT / "server_training_20261124/environment_contact_replay_20261124/replay_1124"
MODEL = BUNDLE / "project/data/environment_contact_replay_20261124/replay_1124/results/seated_dynamics_v2/seated_field_h723.json"
TRIALS = {"214145": 3.7446676914733845, "214945": 3.79}
CAP = np.array([20, 20, 2, 20, 20, 2], dtype=np.float32)
KNEES = [1, 4]
HIPS = [0, 3]
SIDES = np.array([1, -1])
SOURCE = r"""
#include "state_estimator.h"
#include "algorithm/history_getup.h"
#include "algorithm/continuous_standing.h"
#include "joint_guard.h"
#include <string.h>

static HistoryGetup history;
static StateEstimator estimator;
static EstimatorQuality quality;
static RlMeasurement measured;

int init(void) {
    memset(&quality, 0, sizeof(quality));
    memset(&measured, 0, sizeof(measured));
    estimator_reset(&estimator);
    history_getup_reset(&history, &measured);
    return continuous_standing_selftest();
}

int tick(int ms, const float *arm, const float *speed, const float *quat,
         const float *omega, const float *acc, int normalize, float upper, float *log) {
    const float w=quat[0], x=quat[1], y=quat[2], z=quat[3];
    measured.gravity[0] = -2*(x*z-w*y);
    measured.gravity[1] = -2*(y*z+w*x);
    measured.gravity[2] = -(1-2*(x*x+y*y));
    memcpy(measured.omega, omega, 3*sizeof(float));
    const int now=ms+1020;
    bool geometry;
    if (now%6==0 || ms<=0) {
        uint32_t ticks[6];
        for (int i=0;i<6;i++) ticks[i]=now;
        geometry=estimator_update_qualified(&estimator,&quality,&measured,quat,arm,
                      speed,omega,acc,ticks,now,.006f);
    } else {
        float unused[6];
        geometry=rl_motor_to_joint(arm,speed,measured.q,unused);
    }
    float limits[4];
    int reason=joint_guard_evaluate(&measured,geometry,limits);
    reason &= ~16;
    if (geometry && measured.q[4]>upper) reason |= 16;
    if (measured.gravity[2]>-cosf(ROBOT_MAX_TILT_RAD)) reason |= 2048;
    HistoryPose pose={0};
    if (!history_getup_pose(&measured,quat,&pose)) reason |= 1;
    memset(log,0,30*sizeof(float));
    memcpy(log+12,measured.q,6*sizeof(float));
    memcpy(log+18,measured.qd,6*sizeof(float));
    log[24]=pose.clearance; log[25]=pose.pitch; log[26]=pose.wheel_spread;
    log[27]=quality.confidence; log[29]=measured.velocity[0];
    if (reason) return reason;
    if (ms<0) {
        history_getup_anchor(&history,&measured);
        history_getup_observe(&history,&measured,&pose,quality.confidence,false,0);
        return 0;
    }
    if (ms==0) history_getup_anchor(&history,&measured);
    if (ms%10==0) {
        if (!history_getup_policy(&history,&measured,&pose,quality.confidence,0,
                quality.reference_realign,ms*.001f,STARTUP_GETUP)) return 4096;
        quality.reference_realign=false;
    }
    float ramp=fminf(1,ms/200.f);
    if (!history_getup_motor(&history,&measured,ramp,log)) return 8192;
    if (normalize && ramp>0 && ramp<1) {
        for (int i=0;i<6;i++)
            history.previous_effort[i]=rl_clip(history.previous_effort[i]/ramp,-1,1);
    }
    memcpy(log+6,history.feedforward,6*sizeof(float));
    log[28]=history.cs_supported;
    return 0;
}
"""


def c_controller(build_dir, source=SOURCE, record_estimator_rejection=False):
    shim = build_dir / "diagnostic.c"
    shim.write_text(source, encoding="utf-8")
    library = build_dir / "diagnostic.so"
    units = [
        "user/algorithm/history_getup.c", "user/algorithm/continuous_standing.c",
        "user/algorithm/rl.c", "user/algorithm/model/model.c",
        "user/algorithm/model/getup_model.c", "user/state_estimator.c",
    ]
    if record_estimator_rejection:
        unit=Path("user/state_estimator.c")
        content=(FIRMWARE/unit).read_text()
        # Annotate the offline copy; preserve every firmware rejection and return.
        content=content.replace("return false;", "do { replay_rejection_line=__LINE__-1; return false; } while (0);")
        instrumented=build_dir/"replay_estimator.c"
        instrumented.write_text("int replay_rejection_line;\n"+content)
        units[units.index(str(unit))]=str(instrumented)
    subprocess.run([
        "gcc", "-O2", "-shared", "-fPIC", "-Iuser", "-Ibuild/history_getup_model",
        "-DROBOT_CONTINUOUS_STANDING=1", "-DROBOT_HISTORY_GETUP=1", "-DROBOT_HISTORY_GETUP_OUTPUT=1",
        "-DROBOT_SEATED_SUPPORTED=1", str(shim), *units, "-lm", "-o", str(library),
    ], cwd=FIRMWARE, check=True)
    dll = ctypes.CDLL(str(library))
    vector = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    dll.tick.argtypes = [ctypes.c_int, *([vector] * 5), ctypes.c_int, ctypes.c_float, vector]
    return dll


def rotation(quat):
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def c_sensor(q, qd, ratio):
    # Invert rl_motor_to_joint so the real estimator traverses the same linkage code.
    beta = SIDES * q[KNEES] + np.pi / 2
    half = np.arctan2(np.sin(beta), ratio + np.cos(beta))
    derivative = .5 + ratio * np.cos(half) / (2 * np.sqrt(1 - (ratio * np.sin(half)) ** 2))
    arm = q.copy()
    speed = qd.copy()
    arm[HIPS] *= SIDES
    arm[KNEES] = arm[HIPS] + 2 * half
    speed[HIPS] *= SIDES
    speed[KNEES] = speed[HIPS] + SIDES * qd[KNEES] / derivative
    return arm, speed


def contact_state(model, data, floor, wheels, base, weight):
    z = np.zeros(4)
    force = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.efc_address < 0 or floor not in (c.geom1, c.geom2):
            continue
        other = c.geom2 if c.geom1 == floor else c.geom1
        body = model.geom_bodyid[other]
        index = wheels.index(body) if body in wheels else (2 if body == base else 3)
        mujoco.mj_contactForce(model, data, i, force)
        z[index] += abs(c.frame.reshape(3, 3)[:, 2] @ force[:3])
    return z[:2] / weight, z[2] > 2., z[3] > 2.


def streak(previous, value):
    return previous + 2 if value else 0


def physics_step(model, data, engine, substeps):
    if engine == "native":
        return lambda: mujoco.mj_step(model, data, nstep=substeps)
    import mujoco_warp as mjw
    import warp as wp

    wp.init()
    device = wp.get_device("cuda:0")
    stream = wp.Stream(device)
    with wp.ScopedDevice(device), wp.ScopedStream(stream):
        warp_model = mjw.put_model(model)
        warp_data = mjw.put_data(model, data, nworld=1, nconmax=128, njmax=512)

    def advance():
        before = data.time
        with wp.ScopedDevice(device), wp.ScopedStream(stream):
            wp.copy(warp_data.qfrc_applied, wp.array(data.qfrc_applied.reshape(1,-1), dtype=wp.float32))
            for _ in range(substeps):
                mjw.step(warp_model, warp_data)
            wp.synchronize_stream(stream)
            data.qpos[:] = warp_data.qpos.numpy()[0]
            data.qvel[:] = warp_data.qvel.numpy()[0]
            data.time = float(warp_data.time.numpy()[0])
        if not np.isclose(data.time-before,.002,atol=2e-6):
            raise RuntimeError(f"Warp failed to advance by 2 ms: {before} -> {data.time}")

    return advance


def run(model, bundle, start, dll, geometry, normalize, upper, until, reference=None, mode=None,
        feedback=None, right_knee_gain=1., right_spring_scale=1., engine="native",
        right_load_friction_arm_m=0., boundary_step=None):
    from contact_replay import FloorContacts, MotorResponse, Plant, as_tensor, floor_start, static_start_height
    spec = bundle["models"]["nominal"]
    if right_load_friction_arm_m:
        if engine != "native" or right_load_friction_arm_m < 0:
            raise ValueError("Load-dependent friction diagnosis requires native contact forces and a positive arm")
        from copy import copy
        model = copy(model)
        knee_dof = int(model.joint("rf1_Joint").dofadr[0])
        unloaded_friction = float(model.dof_frictionloss[knee_dof])
    plant = Plant(spec, bundle["calibration"], "cpu")
    response = MotorResponse(bundle["motor_response"], 1, .002, "cpu")
    strength = as_tensor([1., right_knee_gain, 1., 1., 1., 1.])
    spring = torch.tensor([[right_spring_scale, 1.]])
    data, floor, belly_geoms, wheels = floor_start(model, start)
    data.qvel[6:] = start["qd_rad_s"]
    data.qvel[3:6] = start["omega_rad_s"]
    ground = FloorContacts(model, spec)
    ground.fixed_lateral = rotation(data.qpos[3:7])[:, 1].copy()
    applied = torch.zeros(1, 6)
    if spec.get("measured_start_preload"):
        static_start_height(model, data, ground, plant, applied)
    mujoco.mj_forward(model, data)
    initial = data.qpos.copy()
    initial_vel = data.qvel.copy()
    base = ground.base
    weight = -model.opt.gravity[2] * model.body_mass.sum()
    wheel_bodies = model.geom_bodyid[wheels].tolist()
    belly_z = np.asarray([g["pos"] for g in spec["bodies"][0]["geoms"]])
    belly_r = np.asarray([g["size"][0] for g in spec["bodies"][0]["geoms"]])
    assert all(g["kind"] == "sphere" for g in spec["bodies"][0]["geoms"])
    assert dll.init()
    log = np.zeros(30, np.float32)
    samples, stop, latch = [], None, None
    loads = stand = best_load = best_stand = lift = 0
    invalid_count = 0
    last_velocity = data.qvel[:3].copy()
    last_q = plant.encoder_positions(as_tensor(data.qpos[7:]), applied)[0].numpy()
    substeps = round(.002 / model.opt.timestep)
    advance = physics_step(model,data,engine,substeps)
    if boundary_step is not None:
        if engine != "native":
            raise ValueError("Measured motion boundaries require native MuJoCo")
        def advance():
            boundary_step(model,data,substeps)
    snapshot_hash = hashlib.sha256(initial.tobytes() + initial_vel.tobytes()).hexdigest()

    def controller(ms, q, qd, quat, omega, acceleration):
        arm, motor_speed = c_sensor(q, qd, spec["linkage_ratio"])
        values = [arm, motor_speed, quat, omega, acceleration]
        return dll.tick(ms, *(np.ascontiguousarray(v, dtype=np.float32) for v in values),
                        normalize, upper, log)

    rot = rotation(initial[3:7])
    for ms in (-40, -30, -20, -10):
        controller(ms, last_q, initial_vel[6:], initial[3:7], initial_vel[3:6],
                   rot.T @ [0, 0, 9.81])
    for ms in range(0, until+1, 2):
        q, qd = as_tensor(data.qpos[7:]), as_tensor(data.qvel[6:])
        measured = plant.encoder_positions(q, applied)[0].numpy()
        quat, omega = data.qpos[3:7].copy(), data.qvel[3:6].copy()
        r = rotation(quat)
        accel = (data.qvel[:3] - last_velocity) / .002
        last_velocity = data.qvel[:3].copy()
        acceleration = r.T @ (accel + np.array([0, 0, 9.81]))
        sensor_qd = (measured - last_q) / .002 if ms else initial_vel[6:]
        last_q = measured.copy()
        reason = controller(ms, measured, sensor_qd, quat, omega, acceleration)
        if reason and stop is None:
            stop = {"ms": ms, "reason": reason, "q": log[12:18].tolist(),
                    "pitch_deg": float(np.degrees(log[25]))}
        if log[28] and latch is None and stop is None:
            latch = ms
        request = log[:6].copy()
        if reference is not None:
            timeline, commands = reference
            if mode == "hold":
                request = commands[np.searchsorted(timeline, ms, side="right") - 1]
            else:
                request = np.array([np.interp(ms, timeline, c) for c in commands.T])
        elif stop is not None:
            request.fill(0)
        clearance = data.qpos[2] + (belly_z @ r[2] - belly_r).min() - spec["floor_z"]
        if engine=="native":
            wheel, belly, forbidden = contact_state(model, data, floor, wheel_bodies, base, weight)
        else:
            wheel, belly, forbidden = np.zeros(2), True, True
        roll = float(np.arctan2(r[2, 1], r[2, 2]))
        pitch = float(np.arcsin(np.clip(-r[2, 0], -1, 1)))
        active = stop is None or reference is not None
        carried = active and not belly and not forbidden and wheel.min() >= .15 and clearance >= .02
        upright = (active and not belly and not forbidden and wheel.min() >= .12 and wheel.sum() >= .55
                   and abs(clearance-spec["standing_clearance_m"]) <= .025
                   and max(abs(roll), abs(pitch)) <= .13962634 and np.abs(omega[:2]).max() <= .5)
        loads, stand = streak(loads, carried), streak(stand, upright)
        best_load, best_stand = max(loads, best_load), max(stand, best_stand)
        lift += 2 * (active and not belly and clearance >= .02)
        samples.append([ms, *measured.tolist(), np.degrees(pitch), *omega, *request.tolist(), *log[6:12],
                        clearance, *wheel.tolist(), int(belly), reason, *q[0].tolist(), *applied[0].tolist()])
        if ms == until or (reference is None and stop is not None and ms >= stop["ms"]+200):
            break
        applied = response.update(as_tensor(request))
        if feedback is not None:
            current_ticks, effort = feedback
            applied = as_tensor([np.interp(ms, current_ticks, c) for c in effort.T])
        applied = applied * strength
        force, bad = plant.effort(q, qd, applied, spring_scale=spring)
        invalid_count += int(bad.item())
        data.qfrc_applied[6:] = force[0].numpy()
        if right_load_friction_arm_m:
            # Evaluate the supported-wheel resistance using the last solved normal load.
            model.dof_frictionloss[knee_dof] = unloaded_friction + right_load_friction_arm_m * wheel[0] * weight
        advance()
        if not np.isfinite(data.qpos).all():
            raise RuntimeError("Nonfinite MuJoCo joint position")
    return dict(initial_sha256=snapshot_hash, stop=stop, latch_ms=latch,
                load_ms=max(0,best_load-2) if engine=="native" else None,
                strict_upright_ms=max(0,best_stand-2) if engine=="native" else None,
                lift_total_ms=int(lift) if engine=="native" else None,
                peak_active_clearance_mm=float(round(1000*max(r[23] for r in samples if stop is None or r[0]<=stop["ms"]),3)),
                spring_table_exceeded=invalid_count, geometry=geometry), samples


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--duration-ms",type=int,default=13000)
    p.add_argument("--screen-right-side",action="store_true")
    p.add_argument("--engine",choices=("native","warp"),default="native")
    p.add_argument("--field-only",action="store_true",help="V2 and the two measured seated starts")
    a=p.parse_args()
    if a.duration_ms<800 or a.duration_ms%2:
        p.error("Use an even duration of at least 800 ms")
    sys.path.insert(0,str(REPLAY))
    from contact_replay import build_model, timeline
    torch.set_num_threads(1)
    v2=json.loads(MODEL.read_text())
    ranged=json.loads((HERE/"hero_left_knee_1126/seated_field_h723_left_travel_candidate.json").read_text())
    tables={}
    starts={}
    real_data=FIRMWARE/"real_data_collection"
    for name,upper in TRIALS.items():
        rows=json.loads((next(real_data.glob("*1127_"+name))/"episode.json").read_text())["samples"]
        tick,prefix,stop=timeline(rows)
        starts[name]=(prefix[0],upper)
        tables[name]=(tick,prefix,stop,rows)
    if not a.field_only:
        q = json.loads((HERE/"results/seated_starts.json").read_text())["bank_2"]["qpos"]
        starts["bank_2"] = (dict(q_rad=q[7:],quaternion_wxyz=q[3:7],qd_rad_s=[0]*6,
                                 omega_rad_s=[0]*3),3.79)
    rep={"model_sha256":hashlib.sha256(MODEL.read_bytes()).hexdigest(),"duration_ms":a.duration_ms,
         "physics":f"{a.engine} MuJoCo, synthetic encoder/IMU, identical solver initialization in each pair",
         "contact_scoring":a.engine=="native",
         "series_columns":["ms",*[f"measured_q{i}" for i in range(6)], "pitch_deg","gx","gy","gz",
                           *[f"submitted{i}" for i in range(6)], *[f"actor{i}" for i in range(6)],
                           "belly_clearance_m","right_load","left_load","belly_contact","guard",
                           *[f"physical_q{i}" for i in range(6)], *[f"drive{i}" for i in range(6)]],
         "cases":{}, "open_loop":{}, "right_side_screen":{}}
    a.out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as tmp:
        dll=c_controller(Path(tmp))
        profiles = [("v2",v2)] if a.field_only else [("v2",v2),("hero_left_travel",ranged)]
        for geometry,bundle in profiles:
            model=build_model(bundle["models"]["nominal"])
            for name,(start,upper) in starts.items():
                case=rep["cases"][geometry+"/"+name]={}
                prior=None
                for label,normalize in (("firmware",0),("training",1),("firmware_repeat",0)):
                    stats, series = run(model,bundle,start,dll,geometry,normalize,upper,a.duration_ms,engine=a.engine)
                    case[label]=stats
                    np.save(a.out/f"{geometry}_{name}_{label}.npy",np.asarray(series))
                    if prior is None:
                        prior=np.asarray(series)
                    if label=="firmware_repeat":
                        stats["bitwise_repeat"] = np.array_equal(np.asarray(series),prior)
                        if a.engine=="native":
                            assert stats["bitwise_repeat"]
                    print(geometry,name,label,stats,flush=True)
                assert len({x["initial_sha256"] for x in case.values()})==1
        model=build_model(v2["models"]["nominal"])
        for name,(tick,prefix,actual_stop,rows) in tables.items():
            transmitted=[f for f in rows if tick<=f["tick_ms"]<actual_stop["tick_ms"] and f["submitted_mask"]==3]
            command_table=(np.array([f["tick_ms"]-tick for f in transmitted]),np.array([f["limited_motor_nm"] for f in transmitted]))
            compare=[*prefix,*[f for f in transmitted if f["tick_ms"]>prefix[-1]["tick_ms"]]]
            result=rep["open_loop"][name]={}
            feedback_table = (command_table[0], np.array([f["feedback_drive_a"] for f in transmitted])
                              * v2["nominal_nm_per_feedback_amp"])
            for method in ("hold", "linear", "feedback_current"):
                s,series=run(model,v2,prefix[0],dll,"v2",0,TRIALS[name],int(command_table[0][-1]),
                             command_table,method,feedback_table if method=="feedback_current" else None,engine=a.engine)
                arr=np.asarray(series)
                ref_ms=np.asarray([(f["tick_ms"]-tick)//2 for f in compare])
                diff=arr[ref_ms,1:7]-np.array([f["q_rad"] for f in compare])
                s["dense_knee_rmse_deg"]=np.degrees(np.sqrt(np.mean(diff[:len(prefix),KNEES]**2,axis=0))).tolist()
                # The trace stores the effort acting on the preceding integration interval.
                fit_error = arr[1:len(prefix),-6:] - feedback_table[1][1:len(prefix)]
                s["dense_current_equivalent_rmse_nm"] = np.sqrt(np.mean(fit_error**2, axis=0)).tolist()
                s["checkpoints"]=[dict(ms=int(arr[i,0]),sim_knee=arr[i,[2,5]].tolist(),
                                      field_knee=np.array(f["q_rad"])[KNEES].tolist(),sim_pitch_deg=float(arr[i,7]),
                                      field_pitch_deg=float(np.degrees(np.arcsin(np.clip(-rotation(np.array(f["quaternion_wxyz"]))[2,0],-1,1)))))
                                  for i,f in zip(ref_ms,compare) if arr[i,0] in (100,200,300,398,598)]
                result[method]=s
                np.save(a.out/f"open_loop_{name}_{method}.npy",arr)
                print("open_loop",name,method,s["dense_knee_rmse_deg"],flush=True)
            if a.screen_right_side:
                result = rep["right_side_screen"][name] = []
                at_598 = next(f for f in compare if f["tick_ms"]-tick==598)
                field_q = np.array(at_598["q_rad"])[KNEES]
                field_pitch = np.degrees(np.arcsin(-rotation(np.array(at_598["quaternion_wxyz"]))[2,0]))
                for gain in (.96, 1., 1.03):
                    for spring in (.9, 1., 1.1):
                        for method in ("hold", "linear"):
                            _, series = run(model,v2,prefix[0],dll,"v2",0,TRIALS[name],598,
                                            command_table,method,right_knee_gain=gain,right_spring_scale=spring,engine=a.engine)
                            trace = np.asarray(series)
                            actual = np.array([f["q_rad"] for f in prefix])[:,KNEES]
                            prefix_error = np.degrees(trace[:len(prefix)][:,[2,5]]-actual)
                            result.append(dict(gain=gain,spring=spring,interpolation=method,
                                               knee_error_deg=np.degrees(trace[-1,[2,5]]-field_q).tolist(),
                                               pitch_error_deg=float(trace[-1,7]-field_pitch),
                                               dense_knee_rmse_deg=np.sqrt(np.mean(prefix_error**2,axis=0)).tolist()))
                print("right_side_screen", name, len(result), flush=True)
    (a.out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    with torch.inference_mode():
        main()

