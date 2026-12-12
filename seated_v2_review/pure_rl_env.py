"""End-to-end six-action control on the unchanged seated V2 physics bundle."""

import json
import math

import mujoco_warp as mjw
import torch
import warp as wp

from full_env import BUNDLE, HERE, install


LEGS = [0, 1, 3, 4]
HIPS = [0, 3]
KNEES = [1, 4]
WHEELS = [2, 5]
DYNAMIC_COURSES = ("dynamic", "dynamic_progression", "mid_preview", "mid_bridge", "seated_unload")
# Pitch rate (rad/s), forward speed (m/s), and recorded-mid fraction of all worlds.
BRIDGE_BANDS = (
    ((.35, 1.25), (.03, .15), 0.),
    ((.50, 2.40), (.04, .18), .05),
    ((.65, 4.00), (.04, .22), .10),
)
HISTORY = 8
FRAME = 25
PRIVILEGED = 22
COURSE = (
    (50, 50, 0, 0, 0),
    (0, 30, 60, 0, 10),
    (0, 12.5, 12.5, 50, 25),
    (0, 10, 10, 10, 70),
)
SEATS = "history_getup_supported_20261124_190510,history_getup_stop_diagnostic_20261124_191810,history_getup_sync_20261124_205749"


def setup():
    _, port = install(pure_actions=True)
    return json.loads(BUNDLE.read_bytes()), port.WheelLegEnv


class RiseEnv:
    def __init__(self, bundle, factory, worlds, seed, bank_path, privileged, stage=1, course="mixed", anti_drift=False,
                 drift_delay_ticks=25, bridge_level=0, seated_fraction=.10, low_fraction=.10,
                 moderate_fraction=.05, high_band=None):
        from observer import angles, rotation

        self.e = e = factory(bundle, "nominal", None, worlds, "seated", seed, "cuda:0", getup_progress=True)
        self.worlds = worlds
        self.rng = torch.Generator(device=e.device).manual_seed(seed+791)
        self.stage = stage
        self.course = course
        self.anti_drift = anti_drift
        self.drift_delay_ticks = drift_delay_ticks
        self.bridge_level = bridge_level
        self.anchored_stance = course == "quiet" or course in DYNAMIC_COURSES
        self.privileged = privileged
        self.ids = torch.arange(worlds, device=e.device)
        ranks = torch.randperm(worlds, device=e.device, generator=self.rng)
        perm = (ranks+.5)/worlds
        self.stage_one_start=(perm>=.5).long()
        if course == "quiet":
            self.stage_one_start.zero_()
        elif course in DYNAMIC_COURSES:
            self.stage_one_start = (ranks >= worlds - round(worlds * .20)).long()
        if course in ("dynamic_progression", "mid_preview", "mid_bridge", "seated_unload"):
            self.moderate_start = ranks >= worlds - round(worlds * moderate_fraction)
        if course == "mid_preview":
            self.stage_one_start[ranks < round(worlds * .10)] = 2
        elif course == "mid_bridge":
            self.stage_one_start[ranks < round(worlds * .30)] = 2
            self.bridge_recorded = ranks < round(worlds * BRIDGE_BANDS[bridge_level][2])
        elif course == "seated_unload":
            low_count = round(worlds * low_fraction)
            seated_count = round(worlds * seated_fraction)
            self.stage_one_start[ranks < low_count] = 3
            self.stage_one_start[(ranks >= low_count) & (ranks < low_count + seated_count)] = 4
        # Stratify the spring groups within each starting condition.
        spring_rank=(2.*perm).remainder(1.)
        if privileged:
            self.training_spring = e.tensor([.85,1.])[(spring_rank>=.5).long()]
        else:
            self.training_spring = e.tensor([.85,1.,1.15])[(spring_rank>=.25).long()+(spring_rank>=.75).long()]
        if self.anchored_stance:
            self.training_spring.fill_(1.)
        self.history = e.qpos.new_zeros((worlds, HISTORY, FRAME))
        self.previous = e.drive.clone()
        self.older = e.drive.clone()
        self.kind = torch.zeros_like(e.age)
        self.seat = torch.zeros_like(e.age)
        self.ready_streak = torch.zeros_like(e.age)
        self.ground_streak = torch.zeros_like(e.age)
        self.load_streak = torch.zeros_like(e.age)
        self.load_best = torch.zeros_like(e.age)
        self.high_streak = torch.zeros_like(e.age)
        self.high_best = torch.zeros_like(e.age)
        self.lifted = torch.zeros_like(e.age, dtype=torch.bool)
        self.succeeded = torch.zeros_like(self.lifted)
        self.hold_origin = e.qpos[:, :2].clone()
        self.hold_origin_set = self.lifted.clone()
        self.peak_distance = e.qpos.new_zeros(worlds)
        self.saturation_ticks = torch.zeros_like(e.age)
        self.failure_bits = torch.zeros_like(e.age)
        self.peak_clearance = e.qpos.new_zeros(worlds)
        self.active_ticks = torch.zeros_like(e.age)
        self.floor_friction = e.qpos.new_ones(worlds)
        self.knee_friction = e.qpos.new_ones(worlds)
        self.floor = e.contacts.floor
        self.friction = wp.to_torch(e.wmodel.geom_friction).expand(worlds, -1, -1).contiguous().clone()
        self.original_floor = self.friction[0, self.floor].clone()
        e.wmodel.geom_friction = wp.from_torch(self.friction, dtype=wp.vec3)
        self.original_joint_friction = e.plant.friction.clone()
        e.plant.friction = e.plant.friction.expand(worlds, -1).clone()
        response = e.motor_response
        self.original_delay = response.delay.clone()
        self.delays = response.delay.expand(worlds, -1).clone()
        self.response_decay = response.decay
        response.slots += 2
        response.buffer = e.drive.new_zeros((response.slots, worlds, 6))
        response.update = self.apply_motor_delay

        from posture_course import equilibrium_starts
        rows = json.loads((HERE / "runs/handoff_course/trajectory_check/inner_equilibrium.json").read_bytes())
        self.static_q = e.tensor(equilibrium_starts(bundle["models"]["nominal"], bundle["calibration"], rows))
        self.static_u = e.tensor([r["motor_nm"] for r in rows])
        self.bank = torch.load(bank_path, map_location=e.device, weights_only=True)
        if self.anchored_stance:
            self.make_standing_reference(bundle, equilibrium_starts)
        bq = self.bank["env.qpos"]
        up = rotation(bq[:, 3:7])[:, 2]
        heights = bq[:, 2] + e._belly_floor_offset(up) - e.floor_z
        self.pools = {1: ((heights >= .140) & (heights <= .165)).nonzero().flatten(),
                      2: ((heights >= .080) & (heights < .140)).nonzero().flatten(),
                      3: ((heights >= .020) & (heights < .080)).nonzero().flatten()}
        if any(not len(ids) for ids in self.pools.values()):
            raise ValueError(f"Missing reset height coverage: {self.bank_counts}")
        if course in DYNAMIC_COURSES:
            velocity = self.bank["env.qvel"]
            pitch_roll = angles(bq[:, 3:7])[:, :2].abs().amax(1)
            angular_speed = velocity[:, 3:6].abs().amax(1)
            forward = rotation(bq[:, 3:7])[:, :, 0]
            forward_speed = (velocity[:, :3] * forward).sum(1).abs()
            gentle = (pitch_roll <= .18) & (angular_speed <= .70) & (forward_speed <= .14)
            high = self.pools[1]
            self.light_high = high[gentle[high]]
            if course in ("dynamic_progression", "mid_preview", "mid_bridge", "seated_unload"):
                if high_band is None:
                    moderate = (pitch_roll <= .22) & (angular_speed <= 1.20) & (forward_speed <= .22) & ~gentle
                else:
                    # The lunge apex arrives faster than the default band; widen
                    # the sampled high pool so those states are actually seen.
                    tilt, rate, speed = high_band
                    moderate = (pitch_roll <= tilt) & (angular_speed <= rate) & (forward_speed <= speed) & ~gentle
                self.moderate_high = high[moderate[high]]
            if course == "mid_bridge":
                rate_band, speed_band, _ = BRIDGE_BANDS[bridge_level]
                mid = self.pools[2]
                nearby = (pitch_roll <= .24) & (angular_speed <= rate_band[1]) & (forward_speed <= speed_band[1])
                self.recorded_mid = mid[nearby[mid]]
            if course in ("mid_bridge","seated_unload"):
                targets = (.12,.10) if course=="mid_bridge" else (.04,.06)
                rows = json.loads((HERE / "results/support_path.json").read_bytes())
                rows = [dict(row, spring=.99, gain=.96) for row in rows
                        if row["valid"] and row["target_m"] in targets]
                if len(rows)!=2:
                    raise ValueError("The calibrated support starts are incomplete")
                if course=="mid_bridge" and self.bridge_recorded.any() and not len(self.recorded_mid):
                    raise ValueError("The recorded mid-height pool is empty")
                self.bridge_q, self.bridge_u = self.nominal_support(bundle, equilibrium_starts, rows)
        self.knee_lower, self.knee_upper = e.knee_limits.unbind(1)
        self.legacy_control = False
        if not torch.allclose(e.cap, e.tensor([20., 20., 2., 20., 20., 2.])) or abs(e.ramp_s-.2)>1e-6:
            raise ValueError("Unexpected V2 limits or startup ramp")

    def nominal_support(self, bundle, equilibrium_starts, rows):
        e = self.e
        qpos = e.tensor(equilibrium_starts(bundle["models"]["nominal"], bundle["calibration"], rows))
        q = qpos[:, 7:]
        motor = e.tensor([row["motor_nm"] for row in rows])
        motor[:, KNEES] *= e.tensor([row["gain"] for row in rows])[:, None]
        spring, invalid = e.plant.spring(q, torch.zeros_like(q))
        if invalid.any():
            raise ValueError("The standing reference exceeds the V2 spring table")
        # Match the same static leg effort at the nominal spring force.
        ratio = e.plant.linkage(q)
        scale_delta = 1. - e.tensor([row["spring"] for row in rows])[:, None]
        extra_knee = -scale_delta * spring * ratio * e.plant.sign
        motor[:, KNEES] += extra_knee
        motor[:, HIPS] -= extra_knee
        if (motor.abs()>e.cap).any():
            raise ValueError("Support preload exceeds the unchanged actuator cap")
        return qpos, motor

    def make_standing_reference(self, bundle, equilibrium_starts):
        e = self.e
        rows = json.loads((HERE / "results/standing_equilibrium.json").read_bytes())
        row = min(rows, key=lambda row: (abs(1. - row["spring"]), abs(1. - row["gain"])))
        qpos, motor = self.nominal_support(bundle, equilibrium_starts, [row])
        q = qpos[:, 7:]
        measured = e.plant.encoder_positions(q, motor)
        joint = torch.zeros_like(motor)
        joint[:, HIPS] = e.plant.sign * (motor[:, HIPS] + motor[:, KNEES])
        joint[:, KNEES] = e.plant.sign * motor[:, KNEES] / e.plant.linkage(measured)
        self.standing_pose = measured[0].clone()
        self.standing_reference = self.standing_pose.clone()
        self.standing_reference[LEGS] += joint[0, LEGS] / e.kp[LEGS]
        self.static_q, self.static_u = qpos, motor

    @property
    def bank_counts(self):
        return {kind: len(ids) for kind, ids in self.pools.items()}

    def apply_motor_delay(self, command):
        m = self.e.motor_response
        m.buffer[m.cursor].copy_(command)
        history = (m.cursor - self.delays) % m.slots
        delayed = m.buffer[history, self.ids[:, None], m.channels]
        m.value.lerp_(delayed, 1. - self.response_decay)
        m.cursor = (m.cursor + 1) % m.slots
        return m.value

    def uniform(self, count, low=0., high=1., width=None):
        shape = (count,) if width is None else (count, width)
        return low + (high-low)*torch.rand(shape, device=self.e.device, generator=self.rng)

    def bank_starts(self, ids, kinds, training):
        for mode, pool in self.pools.items():
            selected = ids[kinds == mode]
            if not len(selected):
                continue
            if mode==3 and training and self.course=="seated_unload":
                continue
            if mode == 2 and training and self.course == "mid_bridge":
                selected = selected[self.bridge_recorded[selected]]
                if len(selected):
                    yield selected, self.recorded_mid
            elif mode != 1 or not training or self.course not in DYNAMIC_COURSES:
                yield selected, pool
            elif self.course == "dynamic":
                yield selected, self.light_high
            else:
                moderate = self.moderate_start[selected]
                if (~moderate).any():
                    yield selected[~moderate], self.light_high
                if moderate.any():
                    yield selected[moderate], self.moderate_high

    def reset(self, ids=None, *, kind=None, spring=None, seated_jitter_rad=None):
        from handoff_curriculum import ENV_FIELDS, OBSERVER_FIELDS

        e = self.e
        ids = self.ids if ids is None else ids
        count = len(ids)
        e._reset_idx(ids)
        if kind is None and self.stage==1:
            kinds = self.stage_one_start[ids]
        elif kind is None:
            draw = self.uniform(count)
            if count == self.worlds:
                draw = (torch.randperm(count, device=e.device, generator=self.rng) + .5) / count
            thresholds = e.tensor(COURSE[self.stage-1]).cumsum(0).div(100.)
            kinds = torch.searchsorted(thresholds, draw)
        else:
            kinds = torch.as_tensor(kind, device=e.device, dtype=torch.long).expand(count)
        if spring is None:
            springs = self.training_spring[ids]
        else:
            springs = torch.as_tensor(spring, device=e.device, dtype=e.qpos.dtype).expand(count)

        self.kind[ids] = kinds
        self.seat[ids] = ids.remainder(3)
        e.qpos[ids] = e.banks[2][self.seat[ids]]
        e.qvel[ids] = 0.
        if seated_jitter_rad is not None or (kind is None and not self.privileged):
            seated = ids[kinds==4]
            jitter = .008 if seated_jitter_rad is None else seated_jitter_rad
            e.qpos[seated[:,None],[7,8,10,11]] += self.uniform(len(seated),-jitter,jitter,4)
        e.motor_response.buffer[:, ids] = 0.
        e.motor_response.value[ids] = 0.
        e.drive[ids] = 0.
        e.pre_enable_wait[ids] = 102
        e.age[ids] = 0
        e.phase[ids] = 0
        previous_frames = []
        static = ids[kinds==0]
        bridge = ids[:0]
        if len(static):
            choice = torch.randint(len(self.static_q), (len(static),), device=e.device, generator=self.rng)
            e.qpos[static] = self.static_q[choice]
            e.motor_response.buffer[:, static] = self.static_u[choice]
            e.motor_response.value[static] = self.static_u[choice]
            e.drive[static] = self.static_u[choice]
            e.phase[static] = 1
            e.pre_enable_wait[static] = 0
        if kind is None and self.course in ("mid_bridge","seated_unload"):
            bridge = (ids[(kinds==2) & ~self.bridge_recorded[ids]] if self.course=="mid_bridge"
                      else ids[kinds==3])
            choice = torch.randint(len(self.bridge_q),(len(bridge),),device=e.device,generator=self.rng)
            e.qpos[bridge] = self.bridge_q[choice]
            e.motor_response.buffer[:,bridge] = self.bridge_u[choice]
            e.motor_response.value[bridge] = self.bridge_u[choice]
            e.drive[bridge] = self.bridge_u[choice]
            e.phase[bridge] = 1
            e.pre_enable_wait[bridge] = 0
        for ids_bank, pool in self.bank_starts(ids, kinds, training=kind is None):
            if not len(pool):
                raise ValueError(f"No matching training snapshots for {self.course}")
            pick = pool[torch.randint(len(pool), (len(ids_bank),), device=e.device, generator=self.rng)]
            for prefix, obj, names in (("env", e, ENV_FIELDS), ("observer", e.observer, OBSERVER_FIELDS)):
                for name in names:
                    getattr(obj,name)[ids_bank] = self.bank[f"{prefix}.{name}"][pick]
            e.motor_response.value[ids_bank] = self.bank["motor.value"][pick]
            buffer = self.bank["motor.buffer"][pick].transpose(0, 1)
            extension = buffer[1:2].expand(e.motor_response.slots-buffer.shape[0], -1, -1)
            extended = torch.cat((buffer[:1], extension, buffer[1:]), 0)
            e.motor_response.buffer[:,ids_bank] = torch.roll(extended,e.motor_response.cursor,dims=0)
            for name in ("gap", "armed", "age", "amp", "dp", "dw", "events"):
                getattr(e, "v2_"+name)[ids_bank] = self.bank["h723."+name][pick]
            e.phase[ids_bank] = 1
            e.pre_enable_wait[ids_bank] = 0
            e.age[ids_bank] = 100
            prior = self.bank["obs.torque_history"][pick].reshape(len(pick),-1,32)
            previous_frames.append((ids_bank,torch.cat((prior[:,:,:6],prior[:,:,9:13],
                prior[:,:,13:19][:,:,LEGS],prior[:,:,13:19][:,:,WHEELS],prior[:,:,19:25],prior[:,:,6:9]),2)))

        start = ids[(kinds==0) | (kinds==4)]
        e.observer.last_q[start] = e._reported_positions(e.qpos[:,7:])[start]
        e.observer.qd[start] = 0.
        e.last_velocity[start] = 0.
        e.episode_length_buf[ids] = 0
        e.slide_origin[ids] = e.qpos[ids,:2]
        self.hold_origin[ids] = e.slide_origin[ids]
        e.spring_force_scale[ids,0] = springs
        if self.privileged or self.anchored_stance:
            e.motor_effectiveness[ids] = 1.
            e.encoder_deflection_scale[ids] = 1.
            self.floor_friction[ids] = 1.
            self.knee_friction[ids] = 1.
            self.delays[ids] = self.original_delay
        else:
            e.motor_effectiveness[ids] = 1.
            e.motor_effectiveness[ids[:,None],LEGS] = self.uniform(count,.92,1.05,4)
            e.encoder_deflection_scale[ids] = self.uniform(count,.85,1.15,6)
            self.floor_friction[ids] = self.uniform(count,.85,1.15)
            self.knee_friction[ids] = self.uniform(count,.85,1.15)
            extra = torch.randint(-1,2,(count,6),device=e.device,generator=self.rng)
            self.delays[ids] = (self.original_delay + extra).clamp(0,e.motor_response.slots-1)
        self.friction[ids,self.floor] = self.original_floor*self.floor_friction[ids,None]
        e.plant.friction[ids[:,None],KNEES] = self.original_joint_friction[KNEES]*self.knee_friction[ids,None]
        if self.anchored_stance and len(static):
            self.initialize_standing_reset(static)
        if len(bridge):
            self.initialize_standing_reset(bridge,disturb_mid=self.course=="mid_bridge")
        for value in (self.previous,self.older,self.ready_streak,self.ground_streak,self.load_streak,self.load_best,self.high_streak,
                      self.high_best,self.lifted,self.succeeded,self.hold_origin_set,self.peak_distance,
                      self.saturation_ticks,self.active_ticks,self.failure_bits,self.peak_clearance):
            value[ids] = 0
        self.previous[ids] = e.drive[ids]/e.cap
        self.older[ids] = self.previous[ids]
        with wp.ScopedStream(e.stream):
            mjw.forward(e.wmodel,e.data)
        e.contacts.update()
        self.history[ids] = self.frame()[ids,None]
        for destination, prior in previous_frames:
            count_past=min(HISTORY-1,prior.shape[1]-1)
            self.history[destination,:-1] = prior[:,:1]
            self.history[destination,-count_past-1:-1] = prior[:,-count_past-1:-1]

    def initialize_standing_reset(self, ids, disturb_mid=False):
        e = self.e
        count = len(ids)
        pitch = self.uniform(count, -.008, .008)
        cos, sin = (pitch * .5).cos(), (pitch * .5).sin()
        qw, qx, qy, qz = e.qpos[ids, 3:7].unbind(1)
        e.qpos[ids, 3:7] = torch.stack(
            (cos * qw - sin * qy, cos * qx + sin * qz, cos * qy + sin * qw, cos * qz - sin * qx), dim=1
        )
        e.qvel[ids, 4] = self.uniform(count, -.06, .06)
        e.qvel[ids[:, None], [8, 11]] = self.uniform(count, -.18, .18, 2)
        if disturb_mid:
            from observer import rotation

            rate_band, speed_band, _ = BRIDGE_BANDS[self.bridge_level]
            directions = torch.where(self.uniform(count,width=2) < .5,-1.,1.)
            e.qvel[ids, 4] = self.uniform(count,*rate_band) * directions[:,0]
            heading = rotation(e.qpos[ids,3:7])[:,:2,0]
            horizontal = self.uniform(count,*speed_band) * directions[:,1]
            e.qvel[ids,:2] = heading / heading.norm(dim=1,keepdim=True).clamp_min(1e-6) * horizontal[:,None]
            e.last_velocity[ids] = e.qvel[ids,:3]
        q, qd = e.qpos[ids, 7:], e.qvel[ids, 6:]
        motor = e.motor_response.value[ids]
        measured = e.plant.encoder_positions(q, motor)
        e.observer.last_q[ids] = measured
        e.observer.qd[ids] = qd
        e.rollout_omega[ids] = e.qvel[ids, 3:6]
        e.last_encoder_deflection[ids] = measured - q
        effort = e.plant.effort(e.qpos[:, 7:], e.qvel[:, 6:], e.motor_response.value,
                                spring_scale=e.spring_force_scale)[0]
        e.qfrc[ids, 6:] = effort[ids]

    def frame(self):
        from observer import rotation

        e = self.e
        q = e._reported_positions(e.qpos[:,7:])
        quat = e.qpos[:,3:7] if self.privileged else e.robot.root_quat_w
        gyro = e.qvel[:,3:6] if self.privileged else e.rollout_omega
        measured_speed = e.qvel[:,6:] if self.privileged else e.observer.qd
        command = e.drive.new_zeros((self.worlds,3))
        command[:,2] = 5.*e.height
        return torch.cat((gyro*.25,-rotation(quat)[:,2,:],e._leg_offsets(q),
                          measured_speed[:,LEGS]*.05,measured_speed[:,WHEELS]*.05,
                          e.drive/e.cap,command),1).clamp(-10.,10.)

    def observation(self):
        from observer import rotation

        e = self.e
        history = self.history.flatten(1)
        true_v = (rotation(e.qpos[:,3:7]).transpose(1,2) @ e.qvel[:,:3,None]).squeeze(2)
        wheels, _, _ = e._contact_values()
        belly = e.contacts.data.net_forces_w[:,e.belly_contact,2].reshape(self.worlds,-1).clamp_min(0.).sum(1)/e.weight
        state = torch.cat((true_v,belly[:,None],e._clearance()[:,None],wheels,e.spring_force_scale,
                           e.motor_effectiveness[:,LEGS],self.floor_friction[:,None],self.knee_friction[:,None],
                           e.encoder_deflection_scale[:,KNEES],self.delays.float()*.1),1)
        return history, state, true_v

    def step(self, action, goal_override=None):
        from observer import angles, rotation

        e = self.e
        issued = action.clone()
        issued[:,WHEELS] *= 2.
        e.phase.copy_((e.age>=e.pre_enable_wait).long())
        e._pre_physics_step(issued)
        leg_action = action
        if not self.legacy_control:
            leg_action = action*(.24+.76*action.square())
            e.pure_wheel_action = action[:,WHEELS]
        reference = self.standing_reference if self.anchored_stance else e.rest
        if goal_override is None:
            for column, index in enumerate(KNEES):
                a = leg_action[:,index]
                rest = reference[index].clamp(self.knee_lower[column],self.knee_upper[column])
                extent = torch.where(a>=0,self.knee_upper[column]-rest,rest-self.knee_lower[column])
                e.goal[:,index] = rest+a*extent
            e.goal[:,HIPS] = reference[HIPS]+math.pi*leg_action[:,HIPS]
        else:
            e.goal[:,KNEES] = goal_override[:,KNEES]
            e.goal[:,HIPS] = goal_override[:,HIPS]
        e._advance()
        e.age.add_(1)
        e.episode_length_buf.add_(1)
        enabled = e.phase>0
        wheels, belly, other = e._contact_values()
        normal = e.contacts.data.net_forces_w[:,e.belly_contact,2].reshape(self.worlds,-1).clamp_min(0.).sum(1)
        clearance = e._clearance()
        rp = angles(e.qpos[:,3:7])[:,:2]
        tilt = rp.abs().amax(1)
        omega = e.qvel[:,3:6]
        forward = rotation(e.qpos[:,3:7])[:,:,0]
        speed = (e.qvel[:,:3]*forward).sum(1)
        distance = (e.qpos[:,:2]-e.slide_origin).norm(dim=1)
        loaded = enabled & ~other & (normal<=2.) & (clearance>=.02) & (wheels.amin(1)>=.12) & (wheels.sum(1)>=.55)
        new_lift = enabled & ~belly & (clearance>=.02) & ~self.lifted
        self.lifted |= new_lift
        self.load_streak.copy_(torch.where(loaded,self.load_streak+1,0))
        self.load_best.copy_(torch.maximum(self.load_best,self.load_streak))
        self.high_streak.copy_(torch.where(loaded & (clearance>=.15),self.high_streak+1,0))
        self.high_best.copy_(torch.maximum(self.high_best,self.high_streak))
        ready = (loaded & ((clearance-e.height).abs()<=.025) & (tilt<=.13962634)
                 & (omega.abs().amax(1)<=.5) & (speed.abs()<=.08))
        previous_streak = self.ready_streak.clone()
        self.ready_streak.copy_(torch.where(ready,self.ready_streak+1,0))
        anchor = (self.ready_streak>=25) & ~self.hold_origin_set
        self.hold_origin.copy_(torch.where(anchor[:,None],e.qpos[:,:2],self.hold_origin))
        self.hold_origin_set |= anchor
        inward = (e.qpos[:,:2]-self.hold_origin).norm(dim=1)
        outside = torch.where(self.hold_origin_set,inward>.30,distance>.60)
        fail = enabled & (other | outside | (tilt>.6981317) | e.pressure_limited
                          | ~torch.isfinite(e.qpos).all(1) | ~torch.isfinite(e.qvel).all(1))
        grounded = torch.zeros_like(fail)
        if self.anchored_stance:
            can_fall = (self.kind != 4) | self.lifted
            self.ground_streak.copy_(torch.where(enabled & can_fall & (clearance < .020), self.ground_streak + 1, 0))
            grounded = self.ground_streak >= 10
            fail |= grounded
        new_success = (self.ready_streak>=1000) & ~self.succeeded & ~fail
        self.succeeded |= new_success
        self.peak_distance.copy_(torch.maximum(self.peak_distance,distance))
        self.peak_clearance.copy_(torch.maximum(self.peak_clearance,torch.where(enabled,clearance,0.)))

        support = (2.*wheels.amin(1)).clamp(0.,1.)
        unload = (1.-normal/e.weight).clamp(0.,1.)
        height = torch.exp(-((clearance-e.height)/.07).square())
        posture = torch.exp(-rp.square().sum(1)/.18**2-omega.square().sum(1)/1.2**2)
        momentum = torch.exp(-(speed/.22).square())
        drive = e.drive/e.cap
        jerk = (drive-2.*self.previous+self.older).square().mean(1)
        rate = (drive-self.previous).square().mean(1)
        saturation = ((drive.abs()-.9)*10.).clamp(0,1)
        self.saturation_ticks.add_(enabled & (saturation.amax(1)>=.98))
        self.active_ticks.add_(enabled)
        sustained = (self.ready_streak//100).float().clamp(0,10)
        step_bonus = ((self.ready_streak//100)>(previous_streak//100)).float()
        reward = (.010*unload + .026*support + .036*height + .045*posture*(.25+.75*support)
                  + .010*momentum*support + .004*sustained + .15*step_bonus
                  - .006*belly - .005*rate - .0025*jerk - .010*saturation.mean(1)
                  - .004*(distance/.6).clamp(0,1) + 12.*new_success - 2.*fail)
        if self.anchored_stance:
            measured = e._reported_positions(e.qpos[:, 7:])
            pose_error = e._leg_offsets(measured) - e._leg_offsets(self.standing_pose[None, :])
            leg_hold = torch.exp(-pose_error.square().mean(1) / .12**2)
            pitch_damping = torch.exp(-omega[:, 1].square() / .45**2)
            reward += support * (.025 * leg_hold + .030 * pitch_damping)
        if self.anti_drift:
            holding = self.hold_origin_set & loaded
            drift_weight = holding.float()
            if self.drift_delay_ticks > 25:
                # Ease the holding penalty in only after a continuous recovery.
                drift_weight *= ((self.ready_streak - self.drift_delay_ticks) / 25.).clamp(0., 1.)
            planar_speed = e.qvel[:, :2].norm(dim=1)
            speed_cost = 1. - torch.exp(-(planar_speed / .045).square())
            position_cost = (inward / .20).clamp_max(1.5)
            reward -= drift_weight * (.030 * speed_cost + .030 * position_cost)
        if self.course == "seated_unload":
            seated = self.kind==4
            on_belly = seated & ~self.lifted
            wheel_effort = drive[:,WHEELS].square().mean(1)
            initial_lift = (clearance/.02).clamp(0.,1.)
            sliding = (distance/.20).clamp(0.,1.)
            reward += on_belly * (.035*unload + .050*initial_lift
                                  - .040*(1.-unload)*wheel_effort - .025*sliding)
            reward += .7 * (seated & new_lift)
        reward = torch.where(enabled,reward,0.)
        self.older.copy_(self.previous)
        self.previous.copy_(drive)
        self.history.copy_(torch.cat((self.history[:,1:],self.frame()[:,None]),1))
        timeout = (e.age-e.pre_enable_wait)>=2200
        invalid = ~torch.isfinite(e.qpos).all(1) | ~torch.isfinite(e.qvel).all(1)
        flags = other.long()+2*outside.long()+4*(tilt>.6981317).long()+8*e.pressure_limited.long()+16*invalid.long()
        self.failure_bits.copy_(torch.where(enabled,flags,0)+32*timeout.long()+64*grounded.long())
        return reward, fail | new_success | timeout, enabled
