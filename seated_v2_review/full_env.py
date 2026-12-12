"""v2-specific adapter for the archived MuJoCo-Warp full-board simulation."""
import hashlib
import importlib.util
import json
import math
import os
import sys
from copy import deepcopy
from pathlib import Path

import torch

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("WHEELLEG_DATA_ROOT","/mnt/d/robomaster_material/electric_contol/zhongzhuang/server_training_20261124"))
PKG=ROOT/"environment_contact_replay_20261124"
BACK=PKG/"contact_gpu/local_handoff_20261121"
BUNDLE=PKG/"replay_1124/results/seated_dynamics_v2/seated_field_h723.json"
HASH="ff34b567b6d25ca764ea66a5114fe565bda589426fb44c676846866dcd97f0f8"
FIELD_GEOMETRIES = {
    "v2": (BUNDLE, HASH),
    "hero-left-travel": (
        HERE/"hero_left_knee_1126/seated_field_h723_left_travel_candidate.json",
        "cadc0a7d2e0625884b2f3250007cd52c98ae3e73361c825d8d20b8aa2211f642",
    ),
}

# Float32 scale used by H723 motor_encode() for C620 wheel commands.
H723_WHEEL_COUNTS_PER_NM = 3302.113037109375
C620_CURRENT_PER_COUNT_A = 20.0 / 16_384


def wheel_current_command(request, gain_nm_per_a):
    """Convert nominal wheel requests to shaft torques in the same axes."""
    # Mirrored CAN signs cancel when converting back to the simulator axes.
    counts = (request[:, 2::3] * H723_WHEEL_COUNTS_PER_NM).clamp(-16_384, 16_384).trunc()
    applied = request.clone()
    applied[:, 2::3] = counts * C620_CURRENT_PER_COUNT_A * gain_nm_per_a
    return applied


def wheel_tyre_model(model, diameter_m, width_m):
    """Update physical tyre cylinders independently of board odometry."""
    model = deepcopy(model)
    wheels = [body for body in model["bodies"] if body["name"] in ("right_wheel", "left_wheel")]
    if len(wheels) != 2 or any(len(body["geoms"]) != 1 or body["geoms"][0]["kind"] != "cylinder"
                               for body in wheels):
        raise ValueError("Expected one cylindrical tyre per wheel")
    for body in wheels:
        body["geoms"][0]["size"][:2] = [diameter_m / 2, width_m / 2]
    return model


def replace(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"Unexpected source anchor {old!r}")
    return text.replace(old,new)

def generated(name,source):
    folder=Path(os.environ.get("WHEELLEG_GENERATED_ROOT", str(HERE/"generated")))
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/name
    if not dest.exists() or dest.read_text()!=source:
        tmp=dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(source)
        tmp.replace(dest)
    return dest

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def init_sensor(env,bundle):
    env.v2_sensor=bundle["h723_support_observation"]
    geoms=[g for g in env.model["bodies"][0]["geoms"] if g["name"].startswith("outer_guide") and g["pos"][0]>0]
    assert len(geoms)==2 and env.mj.ntendon==2 and len(env._sphere_radii)==66
    env.v2_guides=env.tensor([g["pos"] for g in geoms])
    env.v2_radii=env.tensor([g["size"][0] for g in geoms])
    zero=env.qpos[:,0]*0
    for key in ("gap","armed","age","amp","dp","dw","events"):
        setattr(env,"v2_"+key,zero.clone())
    env.v2_gap.fill_(float("nan"))
    env.v2_age.fill_(1.)

def start_bank(env):
    records=json.loads((HERE/"results/seated_starts.json").read_text())
    names=os.environ.get("V2_SEATS","bank_0,bank_1,bank_2").split(",")
    assert len(names)==3
    return env.tensor([records[k]["qpos"] for k in names])

def reset_sensor(env,ids):
    env.v2_gap[ids]=float("nan")
    env.v2_age[ids]=1.
    for key in ("armed","amp","dp","dw","events"):
        getattr(env,"v2_"+key)[ids]=0.

def update_sensor(env):
    from observer import rotation
    c=env.v2_sensor
    up=rotation(env.qpos[:,3:7])[:,2]
    gap=(env.qpos[:,2]-env.terrain_z+(up@env.v2_guides.T-env.v2_radii).amin(1))*1000
    arm=(env.v2_armed>0)|(gap>c["gap_mm"]+12.)
    cross=(env.v2_gap>c["gap_mm"])&(gap<=c["gap_mm"])&arm
    speed=(env.v2_gap-gap)*.5
    event=cross&(speed>.08)&(env.qvel[:,4]>1.)
    env.v2_gap.copy_(gap)
    env.v2_armed.copy_(arm&~cross)
    env.v2_events.add_(event)
    env.v2_amp.copy_(torch.where(event,c["gain"]*speed.clamp_max(c["max_speed_m_s"]),env.v2_amp))
    age=torch.where(event,0.,env.v2_age)
    phase=2*math.pi*c["hz"]*age
    envelope=env.v2_amp*torch.exp(-c["decay"]*phase)*(age<=.15)
    env.v2_dp.copy_(envelope*(1-phase.cos())/(2*math.pi*c["hz"]))
    env.v2_dw.copy_(envelope*(phase.sin()-c["decay"]*(1-phase.cos())))
    env.v2_age.copy_((age+.002).clamp_max(1.))

def observed_quat(env):
    from observer import angles
    raw=env.qpos[:,3:7]
    r,p,y=angles(raw).unbind(1)
    r,p,y=r*.5,(p+env.v2_dp)*.5,y*.5
    cr,cp,cy=r.cos(),p.cos(),y.cos()
    sr,sp,sy=r.sin(),p.sin(),y.sin()
    out=torch.stack((cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy),1)
    return torch.where((env.v2_dp==0)[:,None],raw,out)

def observed_omega(env):
    w=env.qvel[:,3:6].clone()
    w[:,1]+=env.v2_dw
    return w

def advance_captured(self):
    import warp as wp
    import mujoco_warp as mjw
    plant = getattr(self, "wheel_plant", None)
    phase = getattr(plant, "estimator_phase_steps", 0)
    feedback = phase - getattr(plant, "feedback_age_steps", 0)
    contact_observer = getattr(self, "observe_contact_step", None)
    boundaries = sorted(set(range(0, 21, 4)) | {phase, phase + 10, feedback, feedback + 10}
                        | set(getattr(plant, "actor_encoder_sample_indices", ())))
    with wp.ScopedStream(self.stream):
        contact_graphs = {}
        if (getattr(self,"capture_contact_impulses",False)
                and getattr(contact_observer,"graph_compatible",False)):
            if not hasattr(self,"v2_contact_graphs"):
                self.v2_contact_graphs = {}
                try:
                    for width in sorted({end-start for start,end in zip(boundaries,boundaries[1:])}):
                        with wp.ScopedCapture(stream=self.stream) as capture:
                            for _ in range(width):
                                mjw.step(self.wmodel,self.data)
                                contact_observer.accumulate()
                        self.v2_contact_graphs[width] = capture.graph
                except (RuntimeError,ValueError) as exc:
                    self.v2_contact_graphs.clear()
                    print(f"Contact graph capture failed; using eager physics: {exc}",flush=True)
            contact_graphs = self.v2_contact_graphs
            if contact_graphs:
                contact_observer.total.zero_()
        if contact_observer is None and not hasattr(self,"v2_graphs"):
            graphs={}
            try:
                for width in (2,4):
                    with wp.ScopedCapture(stream=self.stream) as capture:
                        for _ in range(width):
                            mjw.step(self.wmodel,self.data)
                    graphs[width]=capture.graph
            except RuntimeError as error:
                if "Warp error: unknown stream" not in str(error):
                    raise
                # A rejected graph capture can still execute on the ordinary stream.
                print("Warp graph capture rejected the stream; using eager physics for this environment.", flush=True)
                graphs.clear()
            self.v2_graphs=graphs
        for index, end in zip(boundaries, boundaries[1:]):
            width = end - index
            self._sim_step_counter=index+1
            self._apply_action()
            if contact_graphs:
                wp.capture_launch(contact_graphs[width],stream=self.stream)
            elif contact_observer is None and self.v2_graphs:
                wp.capture_launch(self.v2_graphs[width],stream=self.stream)
            else:
                for substep in range(index, end):
                    mjw.step(self.wmodel,self.data)
                    if contact_observer is not None:
                        contact_observer(substep)
        self._sim_step_counter=20
        if contact_graphs:
            contact_observer.finish_interval()
    self.contacts.update()

def install(*, pure_actions=False, field_geometry="v2", wheel_current_gain_nm_per_a=None,
            wheel_tyre_size_m=None):
    bundle, expected_hash = FIELD_GEOMETRIES[field_geometry]
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Field geometry fingerprint mismatch: {bundle}")
    sys.path.insert(0,str(BACK))
    module("native_model",BACK/"native_model.py")
    src=(BACK/"inputs/isaaclab/physx_task.py").read_text()
    src=replace(src,"        if not points:",'        if not points and self._sphere_centres is not None:\n            points.append(self._sphere_centres)\n        if not points:')
    src=replace(src,"        self.plant = Plant(", "        init_sensor(self,bundle)\n        self.plant = Plant(")
    src=replace(src,'        self.banks = [self.tensor(bundle["banks"][geometry][k]) for k in STAGES]',
                '        self.banks = [self.tensor(bundle["banks"][geometry][k]) for k in STAGES]\n        self.banks[2] = start_bank(self)')
    src=replace(src,"        if index % 10 == 0:",
                "        if index % 4 == 0:\n            update_sensor(self)\n"
                "        phase = getattr(getattr(self, 'wheel_plant', None), 'estimator_phase_steps', 0)\n"
                "        if index % 10 == phase:")
    if pure_actions:
        src=replace(src,"        upper = self.cap",'''        if hasattr(self, "pure_wheel_action"):
            a = self.pure_wheel_action
            neutral_damping = (1. - 2. * a.abs()).clamp_min(0.)
            motor[:, WHEELS] = self.cap[WHEELS] * a - self.kd[WHEELS] * qd[:, WHEELS] * neutral_damping
        if hasattr(self, "pure_trace"):
            self.pure_trace["before_limit"].copy_(motor)
        upper = self.cap''')
        src=replace(src,"        applied = self.motor_response.update(self.drive)",'''        if hasattr(self, "pure_trace"):
            self.pure_trace["after_limit"].copy_(motor.clamp(lower, upper))
            self.pure_trace["submitted"].copy_(self.drive)
        applied = self.motor_response.update(self.drive)''')
    if wheel_current_gain_nm_per_a is not None:
        gain = tuple(float(value) for value in wheel_current_gain_nm_per_a)
        if len(gain) != 2 or any(not math.isfinite(value) or value <= 0 for value in gain):
            raise ValueError("Expected positive shaft gains for right and left wheels, in N·m/A")
        src=replace(src,"        init_sensor(self,bundle)",
                    f"        self.wheel_current_gain = self.tensor({gain!r})\n        init_sensor(self,bundle)")
        src=replace(src,"self.motor_response.update(self.drive)",
                    "self.motor_response.update(wheel_current_command(self.drive, self.wheel_current_gain))")
    if wheel_tyre_size_m is not None:
        size = tuple(float(value) for value in wheel_tyre_size_m)
        if len(size) != 2 or any(not math.isfinite(value) or value <= 0 for value in size):
            raise ValueError("Expected positive tyre diameter and tread width in metres")
        src=replace(src,'        self.model = model = bundle["models"][geometry]',
                    f'        self.model = model = wheel_tyre_model(bundle["models"][geometry], {size[0]!r}, {size[1]!r})')
    src=replace(src,"        super()._reset_idx(env_ids)", "        super()._reset_idx(env_ids)\n        reset_sensor(self,env_ids)")
    # The environment uses measured attitudes for policy, observer and board.
    # Physical clearance and physical termination/rewards use rigid link states.
    for begin,end in (("    def _clearance(","    def _pre_physics_step("),("    def _get_dones(","    def _get_observations(")):
        a,b=src.index(begin),src.index(end)
        src=src[:a]+src[a:b].replace("self.robot.data.root_quat_w","self.qpos[:,3:7]").replace("self.robot.data.root_ang_vel_b","self.qvel[:,3:6]")+src[b:]
    variant = ""
    if wheel_current_gain_nm_per_a is not None or wheel_tyre_size_m is not None:
        variant = "_wheel_" + hashlib.sha256(src.encode()).hexdigest()[:12]
    phys=generated(f"physx_task{variant}.py",src)
    portable=(BACK/"portable_wheelleg.py").read_text()
    portable=replace(portable,"HERE = Path(__file__).resolve().parent",f"from full_env import init_sensor, update_sensor, reset_sensor, observed_quat, observed_omega, start_bank, wheel_current_command, wheel_tyre_model\nHERE = Path({str(BACK)!r})")
    portable=replace(portable, "        self.mj = build_model(self.model)",
                     "        from warp_contact_contract import put_contact_compatible_model\n"
                     "        self.mj = build_model(self.model)")
    portable=replace(portable, "self.wmodel = mjw.put_model(self.mj)",
                     "self.wmodel = put_contact_compatible_model(self.mj)")
    portable=replace(portable,'SOURCE = INPUTS / "isaaclab" / "physx_task.py"',f"SOURCE = Path({str(phys)!r})")
    portable=replace(portable,"str(SOURCE.parent)",'str(INPUTS / "isaaclab")')
    portable=replace(portable,"return self.sim.qpos[:,3:7]","return observed_quat(self.sim)")
    portable=replace(portable,"return self.sim.qvel[:,3:6]","return observed_omega(self.sim)")
    portable=replace(portable,"nconmax=30, njmax=100","nconmax=80, njmax=260")
    rise_travel=float(os.environ.get("WHEELLEG_RISE_TRAVEL_M", ".60"))
    if not (0. < rise_travel <= 1.20):
        raise ValueError("Invalid simulated rise travel limit")
    if rise_travel != .60:
        portable=replace(portable, "torch.where((self.phase >= 2) & ~transfer, .30, .60)",
                         f"torch.where((self.phase >= 2) & ~transfer, .30, {rise_travel!r})")
    p=module("portable_wheelleg",generated(f"portable_wheelleg{variant}.py",portable))
    if os.environ.get("V2_FAST")=="1":
        p.WarpBackend._advance=advance_captured
    # All base collision geoms are spheres; the generic box/mesh fallback has
    # been handled by the loader. Use exact support for every body orientation.
    p.WarpBackend._belly_floor_offset=lambda self,up:(up@self._sphere_centres.T-self._sphere_radii).amin(1)
    r=module("run_local_torque",BACK/"run_local_torque.py")
    orig=r.main
    def with_bundle():
        sys.argv+=["--model-bundle",str(bundle)]
        return orig()
    r.main=with_bundle
    return r,p
