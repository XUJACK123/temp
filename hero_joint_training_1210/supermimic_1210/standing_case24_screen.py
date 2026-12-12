"""Paired complete reset screening of Case 24's approach to standing."""
import json
import time
from unittest.mock import patch

import numpy as np
import torch

from coordination_target_control import KNEES, WHEELS, wrap
from train_fudan_recover import apply_seated_offsets
from standing_approach_gate import ApproachGate
from standing_baseline import metrics


def save_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def case24_offsets(path, seed, device):
    observations = json.loads(path.read_text())
    offsets = torch.tensor([row["initial_roll_pitch_joints_rad"] for row in observations
                            if row["split"]=="fit"], device=device)
    offsets -= offsets.mean(0)
    generator = torch.Generator(device=device).manual_seed(seed)
    pose = (torch.rand((36,6), generator=generator, device=device)[24]*2-1)*(.15*torch.pi/180)
    return pose, offsets


def paired_reset(env, seed, baseline, observed, arm, *, arms=3, vary=None):
    env.seat.fill_(0)
    env.reset(env.ids)
    pairs = env.n//arms
    pair = env.ids//arms
    vary_offsets = arms==3 if vary is None else vary

    def offsets(target, _seed, _second_seed):
        offset = baseline.expand(pairs, -1).clone()
        if vary_offsets:
            deviations = torch.cat((observed,.5*observed[:1]),dim=0)
            n = pairs//2
            offset[n:] += deviations[torch.arange(pairs-n,device=offset.device)%len(deviations)]
        apply_seated_offsets(target, target.ids, offset[pair])
        return offset[pair]

    with patch("train_hero_fold_1207.vary_seated_starts", offsets):
        arm(env, seed)
    driver = env.e.wheel_plant.hero_port().driver
    state = dict(qpos=env.e.qpos, qvel=env.e.qvel, board=env.history.flatten(1),
                 control=env.parameter, driver=driver.value, driver_queue=driver.buffer.transpose(0, 1).flatten(1))
    for name, value in state.items():
        grouped = value.reshape(pairs, arms, -1)
        if not torch.equal(grouped, grouped[:, :1].expand_as(grouped)):
            raise ValueError(f"Different initial {name} within Case 24 comparison triplets")
    return {f"initial_{name}": value.cpu().numpy().copy() for name, value in state.items()}


def make_gate(folder, device):
    report = json.loads((folder/"gate_report.json").read_text())
    if not report["passed"]:
        raise ValueError("Case 24 entry gate must pass the whole-trajectory validation")
    state = torch.load(folder/"gate.pt", map_location=device, weights_only=True)
    return ApproachGate(**state)


class ApproachControl:
    def __init__(self, env, pitch_direction, wheel_direction):
        self.rest = env.e.rest[list(KNEES)].clone()
        self.reference = env.coordination_target_reference.clone()
        self.scale = env.coordination_target_scale.clone()
        port = env.e.wheel_plant.hero_port()
        self.beta, self.k0, self.ks = port.beta, port.k0, port.ks
        self.u, self.v = port.u, port.v
        self.encoder = env.e.wheel_plant.encoder_scale.abs()
        self.pitch_direction = pitch_direction
        self.wheel_direction = wheel_direction

    def leg_delta(self, h, action, length_shift=None):
        board = h[:,-32:]
        current = self.rest + board[:,(10,12)]
        target = self.reference[list(KNEES)]+self.scale[list(KNEES)]*action[:,KNEES]
        current_bend = self.beta+(current-self.k0)*self.ks
        target_bend = self.beta+(target-self.k0)*self.ks
        square = self.u.square()+self.v.square()
        factor = 2*self.u*self.v
        current_length = (square+factor*current_bend.cos()).sqrt()
        target_length = (square+factor*target_bend.cos()).sqrt()
        if length_shift is None:
            shift = -.25*(target_length-current_length).clamp_min(0)
            length = target_length+shift
            bound = .05
        else:
            shift = length_shift[:,None]
            length = (target_length+shift).clamp((self.u-self.v).abs()+.001,self.u+self.v-.001)
            bound = .10
        desired_bend = torch.acos(((length.square()-square)/factor).clamp(-1,1))
        desired_bend = torch.where(target_bend.sin()<0, -desired_bend, desired_bend)
        knee = wrap(desired_bend-target_bend)/(self.ks*self.scale[list(KNEES)])
        leg = torch.zeros_like(action)
        leg[:,KNEES] = torch.where(shift!=0, knee, 0).clamp(-bound,bound)
        return leg

    def wheel_delta(self, h, action, speed=1., pitch=1.):
        board = h[:,-32:]
        wheel_speed = 20*board[:,(15,18)]/self.encoder
        command = -.20*speed*self.wheel_direction*wheel_speed.mean(1) + pitch*self.pitch_direction*4*board[:,1]
        wheel = torch.zeros_like(action)
        wheel[:,WHEELS] = (command[:,None]/self.scale[list(WHEELS)]).clamp(-.05,.05)
        return wheel


class WheelRateTrial:
    """Isolated rate-feedback takeover that matches the legacy request on entry."""
    def __init__(self, controller, mask):
        self.legacy = controller.request
        self.controller = controller
        self.mask = mask
        self.bias = controller.action[:,WHEELS].clone().zero_()
        self.started = torch.zeros_like(mask)
        self.weight = 0.

    def request(self, q, qd, direct):
        original = self.legacy(q,qd,direct)
        if isinstance(self.weight,float) and self.weight == 0:
            return original
        active = self.mask & self.controller.active & self.controller.mask
        if torch.is_tensor(self.weight):
            active &= self.weight[:,0]>0
        new = active & ~self.started
        wheel_scale = self.controller.scale[list(WHEELS)]
        setpoint = wheel_scale*self.controller.action[:,WHEELS]
        # Preserve the actual pre-limit wheel torque at the switch. Wheel
        # velocity stays the feedback variable as the robot moves afterward.
        bias = original[:,WHEELS]/self.controller.wheel_kd + qd[:,WHEELS] - setpoint
        self.bias = torch.where(new[:,None],bias,self.bias)
        self.started |= new
        rate = self.controller.wheel_kd*(setpoint+self.bias-qd[:,WHEELS])
        change = (rate-original[:,WHEELS]).clamp(-.25,.25)
        request = original.clone()
        request[:,WHEELS] += self.weight*change*active[:,None]
        return request


class Case24Handoff:
    """Compare an elongated controller fade with an onboard rate-gated fade."""
    def __init__(self, group, gate):
        self.group, self.gate = group, gate
        self.quiet = torch.zeros_like(group)
        self.steps = torch.zeros_like(group)
        self.started = torch.full_like(group, -1)
        self.finished = torch.full_like(group, -1)

    def __call__(self, board, tick, legacy):
        # Onboard gyro history has scale .25 and its first two axes are roll/pitch.
        quiet = (board[:,-32:-30].abs().amax(1)<=.10) & (self.gate.age>0) & (tick>=195)
        self.quiet = torch.where(quiet,self.quiet+1,0)
        self.steps = (self.steps+(self.quiet>=3)).clamp_max(35)
        # Finish before the last identified local-feedback reference frame.
        progress = (self.steps/35).clamp_min(max(0.,min(1.,(tick-270)/65)))
        slow = max(0.,min(1.,(tick-195)/55))
        fraction = torch.where(self.group==0,legacy.flatten(),torch.where(self.group==1,slow,progress))
        self.started = torch.where((fraction>0)&(self.started<0),tick*10,self.started)
        self.finished = torch.where((fraction>=1)&(self.finished<0),tick*10,self.finished)
        return fraction[:,None]


class Case24HeightHold:
    """High clearance feedback using only the frozen onboard observer."""
    def __init__(self, env, group, observer, control, target_height):
        self.group, self.observer, self.control = group, observer, control
        self.target = target_height
        self.consecutive = torch.zeros_like(env.elapsed)
        self.started = torch.full_like(env.elapsed,-1)
        self.weight = torch.zeros_like(env.elapsed,dtype=torch.float)

    def delta(self, history, action, tick, estimate=None):
        if estimate is None:
            estimate = self.observer(history)
        height, vertical_rate = estimate[:,21], estimate[:,4]
        gyro = history[:,-32:-30]*4
        lives = (estimate[:,27]>.5) & (height>=.133) & (gyro.abs().amax(1)<1.4)
        lives &= estimate[:,5:7].abs().amax(1)<.22
        self.consecutive = torch.where(lives,self.consecutive+1,0)
        fires = (self.consecutive>=3)&(self.started<0)&(self.group!=0)&(tick>=120)
        self.started = torch.where(fires,tick*10,self.started)
        enabled = (self.started>=0)&(estimate[:,27]>.5)
        self.weight = (self.weight+torch.where(enabled,.10,-.20)).clamp(0,1)
        height_error = self.target-height
        lift = (.55*height_error-.072*vertical_rate).clamp(-.018,.022)
        leg = self.control.leg_delta(history,action,lift)
        wheel = torch.zeros_like(action)
        pitch_command = self.control.pitch_direction*.035*(gyro[:,1]/.75+.7*estimate[:,6]/.10)
        wheel[:,WHEELS] = (pitch_command.clamp(-.05,.05)*(self.group==2))[:,None]
        return (leg+wheel)*self.weight[:,None]


class PitchResponseTrial:
    """Small onboard-triggered signed wheel and hip pulses on independent resets."""
    def __init__(self, env, actor, group, control):
        self.group = group
        self.axis = (env.ids//3)%2
        self.height = Case24HeightHold(env,torch.ones_like(group),actor.second.observer,control,.165)
        self.streak = torch.zeros_like(group)
        self.start = torch.full_like(group,-1)
        self.direction = torch.where(group==1,1.,torch.where(group==2,-1.,0.))

    def delta(self, history, action, tick):
        estimated = self.height.observer(history)
        carry = self.height.delta(history,action,tick,estimated)
        suitable = (estimated[:,21]>=.140)&(estimated[:,21]<=.178)&(estimated[:,27]>.5)
        suitable &= (history[:,-32:-30].abs().amax(1)<=.15)&(estimated[:,5:7].abs().amax(1)<=.13)
        self.streak = torch.where(suitable,self.streak+1,0)
        starts = (self.start<0)&(self.streak>=3)&(tick>=205)&(tick<=262)
        self.start = torch.where(starts,tick,self.start)
        elapsed = tick-self.start
        pulse = self.direction*((self.start>=0)&(elapsed<4))
        command = torch.zeros_like(carry)
        command[:,WHEELS] = (.045*pulse*(self.axis==0))[:,None]
        command[:,0] = .030*pulse*(self.axis==1)
        command[:,3] = -command[:,0]
        return carry+command


class HighCaptureTrial:
    """Reuse the identified coupled standing feedback after an onboard-ready handoff."""
    def __init__(self, actor, teacher, group):
        self.actor, self.teacher, self.group = actor, teacher, group
        self.ready_frames = torch.zeros_like(group)
        self.start = torch.full_like(group,-1)
        self.capture = None

    def delta(self, history, action, tick):
        board_plant = self.actor.second.plant
        if tick<170 or board_plant is None:
            return torch.zeros_like(action)
        y = board_plant.y
        ready = (y[:,21]>=.140)&(y[:,21]<=.176)&(y[:,27]>.5)
        ready &= (y[:,22:24].amin(1)>.08)&(y[:,5:7].abs().amax(1)<.13)
        ready &= (history[:,-32:-30].abs().amax(1)<.18)&(y[:,4].abs()<.30)
        self.ready_frames = torch.where(ready,self.ready_frames+1,0)
        enter = (self.group!=0)&(self.start<0)&(self.ready_frames>=3)
        self.start = torch.where(enter,tick,self.start)
        if self.capture is None:
            self.capture = self.teacher.CaptureBalance(
                board_plant,*self.actor.second.poses,[(1.2,20.,35.,0.)]*len(action),
                torch.zeros_like(enter))
        self.capture.arm_lanes(enter,y[:,:21],y[:,21])
        age = torch.where(self.start>=0,tick-self.start,0)
        target = self.capture.step(action,age,measurement=y[:,:21])
        bound = torch.where(self.group==1,.10,.25)[:,None]
        delta = (target-action).clamp(-bound,bound)
        return torch.where((self.start>=0)[:,None],delta,0)


def outcomes(rows):
    return dict(entered=sum(r["first_ms"] is not None for r in rows),
                guards=sum(r["guard"]!=0 for r in rows),
                recovered=sum(r["recovered"] for r in rows),
                **{f"s{t}":sum(r["bounded_ms"]>=1000*t for r in rows) for t in (1,3,10)})


def wheel_sign(folder, seed):
    with np.load(folder/"board_action.npz") as captured, np.load(folder/f"seed_{seed}.npz") as physical:
        board, labels, action, motors = (captured[key] for key in ("board","group","action","motor_nm"))
        sample = physical["samples"]
    changes = []
    for triplet in range(12):
        plus, minus = (3*triplet+int(np.flatnonzero(labels[3*triplet:3*triplet+3]==g)[0]) for g in (1,2))
        indices = [plus, minus]
        if board.shape[1]<=206 or (sample[indices,206,2]!=0).any() or not (sample[indices,206,1]>0).all():
            continue
        diffs = action[indices,200:206,1] - action[indices,200:206,0]
        if (np.abs(diffs[:, :, [0,1,3,4]])>1e-7).any() or not (diffs[0,:,WHEELS]>0).any() or not (
                diffs[1,:,WHEELS]<0).any():
            raise ValueError("Expected a pure bipolar wheel action pulse")
        pre_state = board[indices,200][:,[0,1,9,10,11,12,15,18]]
        distance = float(np.linalg.norm(pre_state[0]-pre_state[1]))
        velocities = board[indices,206][:,[15,18,1]]-board[indices,200][:,[15,18,1]]
        motor_change = motors[indices,201][:,[5,4]]-motors[indices,200][:,[5,4]]
        changes.append(dict(pair=triplet, board_distance=distance, response=(velocities[0]-velocities[1]).tolist(),
                            motor_response_nm=(motor_change[0]-motor_change[1]).tolist()))
    comparable = [r for r in changes if r["board_distance"]<=.5]
    median = np.median([r["response"] for r in comparable],axis=0) if comparable else np.zeros(3)
    motor = np.median([r["motor_response_nm"] for r in comparable],axis=0) if comparable else np.zeros(2)
    same = (median[0]*median[1]>0) and np.min(np.abs(median[:2]))>.0005
    passed = len(comparable)>=6 and bool(same) and abs(median[2])>.00125 and bool((motor>0).all())
    result = dict(passed=passed, pulse_ms=[2000,2060], comparable=len(comparable), pairs=changes,
                  median=median.tolist(), first_tick_motor_nm= motor.tolist(),
                  pitch_direction=-float(np.sign(median[2])), wheel_direction=float(np.sign(median[0])))
    save_json(folder/"wheel_sign.json",result)
    if not passed:
        raise ValueError(f"Wheel sign preflight did not resolve the direction: {result}")
    return result


@torch.inference_mode()
def run_batch(folder, gate_folder, actor, factory, ref, config, teacher, env_type, arm, seed,
              data, mode, pitch_direction=0, wheel_direction=0, *, count=36, control_grid=None,
              grid_arms=None, offset_scale=1., record_full=False, native_routing=False):
    if folder.exists():
        folder.rename(folder.with_name(f"{folder.name}_incomplete_{time.time_ns()}"))
    torch.manual_seed(seed)
    env = env_type(factory,count,seed,ref)
    handoff = None
    try:
        teacher.configure(env,config)
        device = env.ids.device
        original, offsets = case24_offsets(data,seed,device)
        arms = grid_arms or (4 if mode in ("wheel_split","wheel_timing","wheel_servo") else 3)
        if count%arms:
            raise ValueError("Every matched pose must be assigned one lane per controller")
        initial = paired_reset(env,seed,original,offsets*offset_scale,arm,arms=arms,
                               vary=True if control_grid else None)
        gate = make_gate(gate_folder,device)
        control = ApproachControl(env,pitch_direction,wheel_direction)
        actor.reset_episode()
        first_board = env.history.flatten(1)
        native_route = torch.cdist(actor.pose(first_board),actor.prototypes).argmin(1)
        if not native_routing:
            # Earlier controller screens deliberately isolate the Case 24 branch.
            actor.route = torch.zeros_like(native_route)
        group = (env.ids%arms + env.ids//arms%arms)%arms
        grid = control_grid(env,actor,group,control) if control_grid is not None else None
        height_hold = Case24HeightHold(env,group,actor.second.observer,control,.165) if mode=="height_hold" else None
        pitch_trial = PitchResponseTrial(env,actor,group,control) if mode=="pitch_response" else None
        high_capture = HighCaptureTrial(actor,teacher,group) if mode=="high_capture" else None
        if mode == "controller_handoff":
            if actor.first.nominal.shape[0]<=335:
                raise ValueError("Case 24 has no local feedback reference through the fade window")
            handoff = Case24Handoff(group,gate)
            actor.first.handoff = handoff
        servo = None
        if mode in ("wheel_servo","servo_confirmation"):
            servo = WheelRateTrial(env.inner,group!=0 if mode=="servo_confirmation" else group>=2)
            env.inner.request = servo.request
        trace = teacher.SupportTrace(folder)
        trace.begin(env)
        positions, boards, actions, ages, motors = [], [], [], [], []
        replay = []
        horizon = {"wheel_sign":270,"pitch_response":330}.get(mode,1500)
        for tick in range(horizon+1):
            trace.sample(env,(env.e.phase>0)&~env.done)
            positions.append(env.e.qpos[:,:2].clone())
            if record_full:
                replay.append(env.e.qpos.clone())
            if tick == horizon or bool(env.done.all()):
                break
            h = env.history.flatten(1)
            weight = gate(h,tick)
            action = actor.actor(h)[0].tanh()
            if native_routing and tick == 0:
                native_route = actor.route.clone()
                paired_routes = native_route.reshape(-1, arms)
                if not torch.equal(paired_routes, paired_routes[:, :1].expand_as(paired_routes)):
                    raise ValueError("Matched starts selected different onboard routes")
            if grid is not None:
                delta = grid.delta(h,action,tick)
            elif high_capture is not None:
                delta = high_capture.delta(h,action,tick)
            elif pitch_trial is not None:
                delta = pitch_trial.delta(h,action,tick)
            elif height_hold is not None:
                delta = height_hold.delta(h,action,tick)
            elif handoff is not None:
                delta = torch.zeros_like(action)
            elif mode == "servo_confirmation":
                fixed = max(0.,min(1.,(tick-200)/5))
                fixed_window = max(0.,min(fixed,(230-tick)/5))
                board_ramp = ((gate.age.float()-1)/5).clamp(0,1)
                servo.weight = (board_ramp*(group==1)+fixed*(group==2))[:,None]
                window = weight*(group==1)+fixed_window*(group==2)
                delta = control.wheel_delta(h,action)*window[:,None]
            elif servo is not None:
                servo.weight = max(0., min(1., (tick-200)/5))
                window = max(0., min(1., (tick-200)/5, (230-tick)/5))
                wheel = control.wheel_delta(h,action)
                delta = wheel*(group%2==1)[:,None]*window
            elif mode == "wheel_split":
                wheel = control.wheel_delta(h,action, speed=(group!=3), pitch=(group!=2))
                delta = wheel * (group!=0)[:,None] * weight[:,None]
            elif mode == "wheel_timing":
                early = max(0., min(1., (tick-195)/5, (225-tick)/5))
                later = max(0., min(1., (tick-205)/5, (235-tick)/5))
                applied = weight * (group==1) + early * (group==2) + later * (group==3)
                delta = control.wheel_delta(h,action) * applied[:,None]
            elif mode == "wheel_sign":
                delta = torch.zeros_like(action)
                sign = torch.where(group==1, 1., torch.where(group==2, -1., 0.))
                if 200<=tick<206:
                    delta[:,WHEELS] = (.035*sign)[:,None]
            else:
                leg = control.leg_delta(h,action)
                wheel = control.wheel_delta(h,action)
                if mode == "combined":
                    delta = (leg+wheel) * (group==1)[:,None] * weight[:,None]
                else:
                    delta = (leg*(group==1)[:,None]+wheel*(group==2)[:,None])*weight[:,None]
            actual = (action+delta).clamp(-1,1)
            if record_full or tick < 330:
                boards.append(h[:,-32:].clone())
                actions.append(torch.stack((action,actual),dim=1))
                ages.append(gate.age.clone())
                motors.append(env.e.wheel_plant.hero_port().driver.value.clone())
            env.step(actual,horizon+1)
        trace.finish(seed)
        xy = torch.stack(positions,dim=1).cpu().numpy()
        board = torch.stack(boards,dim=1).cpu().numpy()
        age = torch.stack(ages,dim=1).cpu().numpy()
        actions_np = torch.stack(actions,dim=1).cpu().numpy()
        labels = group.cpu().numpy()
        np.savez_compressed(folder/"board_action.npz", board=board, age=age, group=labels, xy=xy,
                            height_target_m=float(env.e.height),
                            native_route=native_route.cpu().numpy(),
                            used_route=actor.route.cpu().numpy() if native_routing else 0,
                            action=actions_np,
                            motor_nm=torch.stack(motors,dim=1).cpu().numpy(), **initial)
        if record_full:
            np.savez_compressed(folder/"replay.npz", qpos=torch.stack(replay,dim=1).cpu().numpy())
        with np.load(folder/f"seed_{seed}.npz") as result:
            sample = result["samples"]
        if mode == "wheel_sign":
            return wheel_sign(folder, seed)
        rows = []
        for lane in range(env.n):
            row = metrics(sample[lane],xy[lane])
            entered = row["first_ms"]
            drop = None if entered is None else row["standing_intervals_ms"][0][1]+10
            around = sample[lane,abs(sample[lane,:,0]-entered)<=200] if entered is not None else []
            later = sample[lane,(sample[lane,:,0]>=drop)&(sample[lane,:,0]<=drop+200)] if drop is not None else []
            live = (sample[lane,:age.shape[1],1]>0)&(sample[lane,:age.shape[1],2]==0)
            trigger = np.flatnonzero((age[lane]==1)&live)
            corrected = np.flatnonzero((abs(actions_np[lane,:,0]-actions_np[lane,:,1]).max(1)>1e-7)&live)
            rows.append(dict(pair=lane//arms,group=int(labels[lane]),lane=lane,native_route=int(native_route[lane]),
                             trigger_ms=int(sample[lane,trigger[0],0]) if len(trigger) else None,
                             first_correction_ms=int(sample[lane,corrected[0],0]) if len(corrected) else None,
                             handoff_start_ms=int(handoff.started[lane]) if handoff is not None else None,
                             handoff_end_ms=int(handoff.finished[lane]) if handoff is not None else None,
                             height_hold_start_ms=int(height_hold.started[lane]) if height_hold is not None else None,
                             pitch_probe_tick=int(pitch_trial.start[lane]) if pitch_trial is not None else None,
                             high_capture_start_ms=int(high_capture.start[lane])*10 if high_capture is not None else None,
                             grid_start_ms=int(grid.started[lane]) if grid is not None else None,
                             rate_servo_started=bool(servo.started[lane]) if servo is not None else None,
                             min_total_load_near_entry=float(around[:,8:10].sum(1).min()) if len(around) else None,
                             max_wheel_gap_after_exit_mm=float(later[:,6:8].max()) if len(later) else None, **row))
        save_json(folder/"rows.json",rows)
        return rows
    finally:
        if handoff is not None:
            del actor.first.handoff
        env.e.close()


def screen(folder, actor, factory, ref, config, teacher, env_type, arm, seed, data):
    check = folder/"wheel_sign_2000ms"
    args = (folder, actor, factory, ref, config, teacher, env_type, arm, seed, data)
    sign = wheel_sign(check,seed) if (check/"board_action.npz").exists() else run_batch(check,*args,"wheel_sign")
    test = folder/"screen"
    rows_file = test/"rows.json"
    directions = (sign["pitch_direction"],sign["wheel_direction"])
    rows = json.loads(rows_file.read_text()) if rows_file.exists() else run_batch(test,*args,"screen",*directions)
    results = {name:outcomes([row for row in rows if row["group"]==i]) for i,name in enumerate(("A","B","C"))}
    base = results["A"]

    def qualifies(r):
        return r["entered"]>=base["entered"] and r["guards"]<=base["guards"] and (
            r["s1"]>=base["s1"]+2 or r["s3"]>=base["s3"]+2)

    winners = [name for name in ("B","C") if qualifies(results[name])]
    selected = max(winners,key=lambda n:tuple(results[n][k] for k in ("s3","s1","recovered"))) if winners else None
    if selected is None:
        before = [r["min_total_load_near_entry"] for r in rows if r["group"]==0 and r["min_total_load_near_entry"] is not None]
        legs = [r["min_total_load_near_entry"] for r in rows if r["group"]==1 and r["min_total_load_near_entry"] is not None]
        if before and legs and np.median(legs)>np.median(before) and (
                results["C"]["s1"]>base["s1"] or results["C"]["recovered"]>base["recovered"]):
            test = folder/"combined"
            path = test/"rows.json"
            combo = json.loads(path.read_text()) if path.exists() else run_batch(test,*args,"combined",*directions)
            combo_base = outcomes([r for r in combo if r["group"]==0])
            results["B+C"] = outcomes([r for r in combo if r["group"]==1])
            results["combined_control"] = combo_base
            base = combo_base
            if qualifies(results["B+C"]):
                selected = "B+C"
    report = dict(groups=results, selected=selected, pitch_direction=sign["pitch_direction"], wheel_direction=sign["wheel_direction"],
                  physics=config["physics"], seed=seed)
    save_json(folder/"screen_report.json",report)


def wheel_followup(folder, actor, factory, ref, config, teacher, env_type, arm, seed, data, *, servo=False):
    original = json.loads((folder/"screen_report.json").read_text())
    if original["selected"] is not None or original["physics"] != config["physics"]:
        raise ValueError("Wheel diagnosis requires the original unsuccessful screen in the same physics")
    args = (folder,actor,factory,ref,config,teacher,env_type,arm,seed,data)
    report = dict(physics=config["physics"], seed=seed, verdict="diagnostic", checks={})
    if servo:
        designs = {"wheel_servo": ("legacy", "legacy_with_feedback", "rate", "rate_with_feedback")}
    else:
        designs = {"wheel_split": ("baseline", "combined", "speed_only", "pitch_only"),
                   "wheel_timing": ("baseline", "detector", "fixed_1950ms", "fixed_2050ms")}
    for mode,names in designs.items():
        test = folder/mode
        path = test/"rows.json"
        rows = json.loads(path.read_text()) if path.exists() else run_batch(
            test,*args,mode,original["pitch_direction"],original["wheel_direction"])
        groups = [[row for row in rows if row["group"]==i] for i in range(len(names))]
        if [len(g) for g in groups] != [9]*4:
            raise ValueError(f"Incomplete {mode} diagnostic groups")
        report["checks"][mode] = {}
        for name,group in zip(names,groups,strict=True):
            report["checks"][mode][name] = dict(**outcomes(group),
                corrected=sum(r["first_correction_ms"] is not None for r in group),
                rate_servo_started=sum(bool(r.get("rate_servo_started")) for r in group),
                best_ms=max(r["bounded_ms"] for r in group),
                stages={stage:sum(r["stage"]==stage for r in group) for stage in sorted({r["stage"] for r in group})})
        save_json(folder/("wheel_servo_trial.json" if servo else "wheel_followup.json"),report)


def confirm_servo(folder, actor, factory, ref, config, teacher, env_type, arm, seed, data):
    original = json.loads((folder/"screen_report.json").read_text())
    trial = json.loads((folder/"wheel_servo_trial.json").read_text())
    if trial["physics"]!=config["physics"] or trial["checks"]["wheel_servo"]["rate_with_feedback"]["s1"]<2:
        raise ValueError("No rate control candidate to confirm")
    test = folder/"servo_confirmation"
    path = test/"rows.json"
    rows = json.loads(path.read_text()) if path.exists() else run_batch(
        test,folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,
        "servo_confirmation",original["pitch_direction"],original["wheel_direction"])
    results = {}
    for i,name in enumerate(("legacy","board_gate","fixed_time_diagnostic")):
        group = [r for r in rows if r["group"]==i]
        if len(group)!=12:
            raise ValueError("Expected 12 complete reset confirmations per group")
        results[name] = dict(**outcomes(group), rate_servo_started=sum(r["rate_servo_started"] for r in group))
    a,b = results["legacy"],results["board_gate"]
    passed = b["entered"]>=a["entered"] and b["guards"]<=a["guards"] and (
        b["s1"]>=a["s1"]+2 or b["s3"]>=a["s3"]+2)
    save_json(folder/"servo_confirmation.json",dict(groups=results, chosen="board_gate" if passed else None,
                                                   physics=config["physics"],seed=seed))


def screen_handoff(folder, actor, factory, ref, config, teacher, env_type, arm, seed, data):
    source = json.loads((folder/"servo_confirmation.json").read_text())
    if source["physics"]!=config["physics"] or source["chosen"] is not None:
        raise ValueError("Handoff screen requires the preceding failed wheel-servo evaluation")
    test = folder/"controller_handoff"
    path = test/"rows.json"
    rows = json.loads(path.read_text()) if path.exists() else run_batch(
        test,folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,"controller_handoff")
    results = {}
    for i,name in enumerate(("legacy","slow_fade","rate_gated_fade")):
        group = [r for r in rows if r["group"]==i]
        if len(group)!=12:
            raise ValueError("Expected 12 matched resets for every controller fade")
        results[name] = dict(**outcomes(group), best_ms=max(r["bounded_ms"] for r in group))
    base = results["legacy"]
    eligible = [n for n,r in results.items() if n!="legacy" and r["entered"]>=base["entered"] and
                r["guards"]<=base["guards"] and (r["s1"]>=base["s1"]+2 or r["s3"]>=base["s3"]+2)]
    chosen = max(eligible,key=lambda n:tuple(results[n][k] for k in ("s3","s1","recovered"))) if eligible else None
    save_json(folder/"controller_handoff.json",dict(groups=results,chosen=chosen,physics=config["physics"],seed=seed))


def screen_height(folder, actor, factory, ref, config, teacher, env_type, arm, seed, data):
    handoff = json.loads((folder/"controller_handoff.json").read_text())
    wheel = json.loads((folder/"screen_report.json").read_text())
    if handoff["physics"]!=config["physics"] or handoff["chosen"] is not None:
        raise ValueError("Height feedback requires the standing failure reproduced in the same simulator")
    test = folder/"height_hold"
    path = test/"rows.json"
    rows = json.loads(path.read_text()) if path.exists() else run_batch(
        test,folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,"height_hold",
        wheel["pitch_direction"],wheel["wheel_direction"])
    results = {}
    for i,name in enumerate(("legacy","height","height_pitch")):
        group = [r for r in rows if r["group"]==i]
        if len(group)!=12:
            raise ValueError("Expected 12 matched starts for each height feedback group")
        results[name] = dict(**outcomes(group),best_ms=max(r["bounded_ms"] for r in group),
            hold_started=sum(r["height_hold_start_ms"]>=0 for r in group))
    base = results["legacy"]
    eligible = [n for n,r in results.items() if n!="legacy" and r["entered"]>=base["entered"] and
                r["guards"]<=base["guards"] and (r["s1"]>=base["s1"]+2 or r["s3"]>=base["s3"]+2)]
    chosen = max(eligible,key=lambda n:tuple(results[n][k] for k in ("s3","s1","recovered"))) if eligible else None
    save_json(folder/"height_hold.json",dict(groups=results,chosen=chosen,physics=config["physics"],seed=seed))


def probe_pitch(folder, actor, factory, ref, config, teacher, env_type, arm, seed, data):
    previous = json.loads((folder/"height_hold.json").read_text())
    if previous["physics"]!=config["physics"] or previous["chosen"] is not None:
        raise ValueError("Pitch response diagnosis requires the incomplete height-hold result")
    test = folder/"pitch_response"
    path = test/"rows.json"
    rows = json.loads(path.read_text()) if path.exists() else run_batch(
        test,folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,"pitch_response")
    with np.load(test/f"seed_{seed}.npz") as physical:
        samples = physical["samples"]
    results = {"wheels":[], "hips":[]}
    for i in range(12):
        case = sorted((row for row in rows if row["pair"]==i),key=lambda r:r["group"])
        lane,tick = (np.array([row[key] for row in case],dtype=int) for key in ("lane","pitch_probe_tick"))
        if (tick<0).any() or tick.max()-tick.min()>8:
            continue
        state = samples[lane,tick]
        ahead = samples[lane,tick+6]
        if (state[:,1]==0).any() or (ahead[:,1]==0).any() or (ahead[:,2]!=0).any():
            continue
        if np.ptp(state[:,3])>12. or np.ptp(state[:,13])>.30:
            continue
        response = {}
        for dt in (1,3,6,9):
            future = samples[lane,tick+dt]
            if (future[:,1]>0).all() and (future[:,2]==0).all():
                change = future[:,13]-state[:,13]
                response[str(dt*10)] = dict(positive_minus_negative_pitch_rate=float(change[1]-change[2]),
                    baseline_pitch_rate_change=float(change[0]), total_wheel_load_bw=future[:,8:10].sum(1).tolist())
        results["wheels" if i%2==0 else "hips"].append(dict(pair=i,trigger_ticks=tick.tolist(),response=response))
    save_json(folder/"pitch_response.json", dict(physics=config["physics"],groups=results,
        scope="Small complete-reset diagnostic. Rerun the candidate over 15 seconds before selection."))


def expanded_pitch(folder, actor, factory, ref, config, teacher, env_type, arm, seed, data):
    pilot = json.loads((folder/"pitch_response.json").read_text())
    if pilot["physics"]!=config["physics"] or any(pilot["groups"].values()):
        raise ValueError("Expanded pitch screen requires the low-coverage pilot")
    test = folder/"pitch_response_expanded"
    path = test/"rows.json"
    rows = json.loads(path.read_text()) if path.exists() else run_batch(
        test,folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,"pitch_response",count=108)
    with np.load(test/f"seed_{seed}.npz") as physical, np.load(test/"board_action.npz") as observed:
        samples, qpos, commands = physical["samples"], observed["initial_qpos"], observed["action"]
    results = {}
    for axis,channel,actuator in ((0,2,"wheels"),(1,0,"hips")):
        admissible = {i:[] for i in range(3)}
        for r in rows:
            t,i,g = r["pitch_probe_tick"],r["lane"],r["group"]
            if r["pair"]%2!=axis or t<0:
                continue
            now, future = samples[i,t],samples[i,t+6]
            if not now[1] or not future[1] or future[2]:
                continue
            if g and (commands[i,t:t+4,1,channel]-commands[i,t:t+4,0,channel]).mean()*(3-2*g)<=.010:
                continue
            admissible[g].append((i,t))

        def close(a,b):
            i,t = a
            j,u = b
            x,y = samples[i,t],samples[j,u]
            if not np.array_equal(qpos[i],qpos[j]) or abs(t-u)>8 or abs(x[3]-y[3])>12 or abs(x[13]-y[13])>.30:
                return float("inf")
            return abs(t-u)/8+abs(x[3]-y[3])/12+abs(x[13]-y[13])/.30

        ordered = sorted((close(a,b),a,b) for a in admissible[1] for b in admissible[2])
        seen = set()
        pairs = []
        for distance, plus, minus in ordered:
            if not np.isfinite(distance):
                break
            if plus[0] in seen or minus[0] in seen:
                continue
            seen.update((plus[0],minus[0]))
            i,t = plus
            j,u = minus
            change = (samples[i,t+6,13]-samples[i,t,13])-(samples[j,u+6,13]-samples[j,u,13])
            drift = [float(samples[p,k+6,13]-samples[p,k,13]) for p,k in admissible[0] if np.isfinite(close(plus,(p,k)))]
            pairs.append(dict(positive_lane=i,negative_lane=j,match_cost=float(distance),
                              response_rad_s=float(change),placebo_changes_rad_s=drift))
        effects = [row["response_rad_s"] for row in pairs]
        median = float(np.median(effects)) if effects else None
        agreed = sum(bool(np.sign(e)==np.sign(median)) for e in effects) if effects else 0
        results[actuator] = dict(eligible={g:len(a) for g,a in admissible.items()},pairs=pairs,
                                median_response_rad_s=median,agreeing_pairs=agreed,
                                direction_confirmed=bool(len(effects)>=4 and abs(median)>=.05 and agreed>=.75*len(effects)))
    save_json(folder/"pitch_response_expanded.json",dict(physics=config["physics"],groups=results))


def screen_high_capture(folder, actor, factory, ref, config, teacher, env_type, arm, seed, data):
    previous = json.loads((folder/"pitch_response_expanded.json").read_text())
    if previous["physics"]!=config["physics"]:
        raise ValueError("Coupled feedback must be evaluated in the same frozen simulator")
    test = folder/"high_capture"
    path = test/"rows.json"
    rows = json.loads(path.read_text()) if path.exists() else run_batch(
        test,folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,"high_capture")
    result = {}
    for i,name in enumerate(("legacy","bounded_capture","wide_capture")):
        group = [r for r in rows if r["group"]==i]
        if len(group)!=12:
            raise ValueError("Expected twelve complete starts in each coupled feedback group")
        result[name] = dict(**outcomes(group),best_ms=max(r["bounded_ms"] for r in group),
                            capture_started=sum(r["high_capture_start_ms"]>=0 for r in group))
    base = result["legacy"]
    eligible = [n for n,r in result.items() if n!="legacy" and r["entered"]>=base["entered"] and
                r["guards"]<=base["guards"] and (r["s1"]>=base["s1"]+2 or r["s3"]>=base["s3"]+2)]
    chosen = max(eligible,key=lambda n:tuple(result[n][k] for k in ("s3","s1","recovered"))) if eligible else None
    save_json(folder/"high_capture.json",dict(groups=result,chosen=chosen,physics=config["physics"],seed=seed))
