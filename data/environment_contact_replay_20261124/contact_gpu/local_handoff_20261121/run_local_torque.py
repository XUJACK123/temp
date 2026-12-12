"""Run reproducible local evaluations and PPO with explicit controller inputs."""
from pathlib import Path
from types import ModuleType
import argparse
import hashlib
import json
import sys

from portable_wheelleg import HERE, INPUTS, WheelLegEnv


def load_module(name, path, source):
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def replace_exact(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f"Unexpected archived source anchor: {old[:65]}")
    return text.replace(old,new)


def load_controller(mode):
    folder = INPUTS / "reachable_getup_20261121"
    sys.path.insert(0, str(folder))
    if mode!="reference":
        path=folder/"seated_teacher.py"
        source=path.read_text(encoding="utf-8")
        source=replace_exact(source,"from observer import angles","from observer import angles\nfrom board_kinematics import BodyKinematics")
        source=replace_exact(source,"        self.pre=self._settings(self.u)",
                             '        self.pulse_delta=env.tensor(choice.get("pulse_delta", [0.]*16)).reshape(1,16)\n'
                             '        self.pre=self._settings(self.u)')
        source=replace_exact(source,"        motor=base[:,:12].reshape(n,4,3)*vcap",
                             "        base=(base+self.pulse_delta).clamp(-1.,1.)\n"
                             "        motor=base[:,:12].reshape(n,4,3)*vcap")
        source=replace_exact(source,'        bodies=bundle["models"]["nominal"]["bodies"]',
                             '        self.kinematics=BodyKinematics(env,bundle["models"]["nominal"])\n        bodies=bundle["models"]["nominal"]["bodies"]')
        begin=source.index("        z=env._clearance()")
        end=source.index("        time=(t-onset)",begin)
        source=source[:begin]+"""        pitch=al[:,1]
        gyro=env.rollout_omega
        omega=gyro[:,1]
        com,wheel,velocity=self.kinematics.relative_state(q,d.root_quat_w,env.observer.velocity)
        lead=com[:,0]-wheel[:,0]
"""+source[end:]
        source=source.replace("d.root_ang_vel_b","gyro")
        load_module("seated_teacher",path,source)

    path = folder / "seated_torque_task.py"
    source = path.read_text(encoding="utf-8")
    source = replace_exact(source,"from physx_task import WheelLegEnv","from portable_wheelleg import WheelLegEnv")
    if mode in ("park","board"):
        start=source.index("    def _park_reference(self):")
        source=source[:start]+replace_exact(source[start:],"if self.teacher is None:","if True:")
    if mode=="board":
        source=replace_exact(source,"        self.parked = torch.zeros_like(self.fresh)",
                              "        self.board_stable = torch.zeros(n, dtype=torch.long, device=dev)\n"
                              "        self.board_latched = torch.zeros_like(self.fresh)\n"
                              "        self.parked = torch.zeros_like(self.fresh)")
        source=replace_exact(source,"        self.parked[ids] = False",
                              "        self.parked[ids] = False\n"
                              "        self.board_stable[ids] = 0\n"
                              "        self.board_latched[ids] = False")
        source=replace_exact(source,"        use_standing = env.phase >= 2\n        drive = torch.where((env.phase==1)[:, None]",
                              "        use_standing = self._board_standing()\n"
                              "        drive = torch.where(((env.phase>0)&~use_standing)[:, None]")
        source=replace_exact(source,"        pre = (elapsed>.64)&(env.phase==1)&~self.parked",
                              "        pre = (elapsed>.64)&(env.phase>0)&~self.board_latched&~self.parked")
        source+="\n"+"""    def _board_standing(self):
        env=self.env
        d=env.robot.data
        q=env._reported_positions(d.joint_pos[:,env.ids])
        tilt=angles(d.root_quat_w)[:,:2].abs().amax(-1)
        z,spread=self._estimate_clearance()
        ready=((env.phase>0)&(tilt<=.13962634)&(spread<=.030)&((z-env.height).abs()<=.02)
               &(env.rollout_omega.abs().amax(-1)<=.5)&(env.observer.velocity[:,0].abs()<=.08)
               &(env._leg_offsets(q).abs().amax(-1)<=.15)&(env.observer.confidence>=.5)&env.observer.valid)
        self.board_stable.copy_(torch.where(ready,self.board_stable+1,0))
        self.board_latched.logical_or_(self.board_stable>=100)
        return self.board_latched
"""
    # The deployed clearance estimator uses the earlier board geometry.
    # Keep it separate from the physical contact surface used by reward and resets.
    source=replace_exact(source, '        self.env = env', '        self.env = env\n'
        '        self.board_points = env.belly_points\n'
        '        if "board_clearance_geoms" in env.model:\n'
        '            corners = env.tensor([[a,b,c] for a in (-1.,1.) for b in (-1.,1.) for c in (-1.,1.)])\n'
        '            self.board_points = torch.cat([(corners * env.tensor(g["size"])) @ rotation(env.tensor([g["quat"]]))[0].T + env.tensor(g["pos"]) for g in env.model["board_clearance_geoms"]])')
    source=replace_exact(source, "(up @ env.belly_points.T).amin(dim=-1)", "(up @ self.board_points.T).amin(dim=-1)")
    load_module("seated_torque_task",path,source)
    return folder


def main():
    options=argparse.ArgumentParser(add_help=False)
    options.add_argument("--observation-mode", choices=("reference","kinematics","park","board"),default="reference")
    options.add_argument("--environment", choices=("field-load-v1", "field-rear-transfer", "field-rear", "field-rest", "field-seat", "archive"),
                         help="Field geometry for fresh runs; select archive to reproduce older runs.")
    options.add_argument("--model-bundle", type=Path, help="Explicit local experiment bundle")
    options.add_argument("--rise-reference", type=Path, help="Validated seated action reference")
    options.add_argument("--bank-source-actor", type=Path, help="Frozen actor used to generate the contact bank")
    options.add_argument("--recovery-checkpoints", action="store_true", help="Commit numbered checkpoint files with matching update counters")
    options.add_argument("--collect-contact-bank",action="store_true")
    options.add_argument("--contact-bank",type=Path)
    curricula = options.add_mutually_exclusive_group()
    curricula.add_argument("--stability-curriculum", action="store_true")
    curricula.add_argument("--transfer-curriculum", action="store_true")
    curricula.add_argument("--field-transfer-curriculum", action="store_true")
    curricula.add_argument("--approach-curriculum", action="store_true")
    curricula.add_argument("--board-handoff-priority",
                           choices=("tilt", "left_right_height_spread", "height_error", "angular_rate",
                                    "forward_speed", "leg_posture", "observer_confidence", "observer_valid", "yaw_rate"))
    curricula.add_argument("--firmware-priority",choices=("yaw_rate","pitch_rate","roll_rate","pitch","roll",
                           "forward_velocity","leg_pose","clearance","wheel_spread","confidence"))
    options.add_argument("--night-course",choices=("support","brake","posture","handoff"))
    options.add_argument("--firmware-header",type=Path)
    options.add_argument("--field-training-seconds", type=int)
    options.add_argument("--local-budget-seconds",type=int)
    options.add_argument("--local-readiness",type=Path)
    options.add_argument("--local-stop-file",type=Path)
    options.add_argument("--local-deadline-unix",type=float)
    options.add_argument("--randomization-profile",choices=("uniform","mixed","edges"),default="uniform")
    options.add_argument("--record-cases", action="store_true")
    options.add_argument("--record-handoff-commands", action="store_true")
    options.add_argument("--require-board-for-transfer", action="store_true",
                         help="Diagnostic: require the board latch before entering the simulator balance phase.")
    options.add_argument("--prefix-eval-steps", type=int)
    options.add_argument("--exhaust-evaluation", action="store_true")
    options.add_argument("--fused-adam", action="store_true")
    options.add_argument("--ppo-minibatch-scale", type=int, default=1)
    options.add_argument("--ppo-learning-rate", type=float)
    local, argv=options.parse_known_args()
    if local.ppo_minibatch_scale < 1:
        options.error("PPO minibatch scale must be positive")
    if local.ppo_learning_rate is not None and not (0 < local.ppo_learning_rate < 1):
        options.error("PPO learning rate must be positive and smaller than one")
    profiles = {
        "field-load-v1": ("wheelleg-field-load-v1.json",
                               "a8b8e222ab666a6106a0277f184000c7c0d9c0ed89421e7875dda4b85b5d6ca2"),
        "field-rear-transfer": ("wheelleg-field-rear-transfer-20261123.json",
                                "b94f87cb27120edc83a22d535519cfd478519ae36e77bb9b598cf33e9f941f2f"),
        "field-rear": ("wheelleg-field-rear-20261122.json",
                       "7040f8acdc2727a7f101f3e40834a49cdbbd123e22b892908d7ceb7f7741d736"),
        "field-rest": ("wheelleg-field-rest-20261122.json",
                       "7675329dd789de8fdacd186a5553c4077d3cca9051240671d996500ff84eaabe"),
        "field-seat": ("wheelleg-field-seat-20261122.json",
                       "470cbd71ab48e965b45cfd3b9ec0eb0100849fd38af31cc8e2a752d4deb2bae5"),
        "archive": ("wheelleg-rail-robust-probe-v1.json",
                    "9405092be87092273e4bfbac727ac247be794ba86f0592776819cb84e7faaad1"),
    }
    WheelLegEnv.uncertainty_profile = local.randomization_profile
    folder = load_controller(local.observation_mode)
    if local.require_board_for_transfer and (not local.record_cases or local.observation_mode != "board"):
        options.error("This diagnostic requires evaluation with board input and recorded cases")
    if local.record_cases and local.observation_mode == "board":
        from seated_torque_task import SeatedTorqueTask
        import torch
        initialize = SeatedTorqueTask.__init__
        def install_board_recorder(task, *args, **kwargs):
            initialize(task, *args, **kwargs)
            if local.require_board_for_transfer:
                task.env.board_transfer_allowed = task.board_latched
            task.ever_board = torch.zeros_like(task.board_latched)
            task.board_ticks = torch.zeros_like(task.board_stable)
            task.board_peak = torch.zeros_like(task.board_stable)
            q = task.env.qpos[:, 7:]
            task.initial_seat = (q[:, None] - task.env.banks[2][None, :, 7:]).square().sum(2).argmin(1)
            if local.record_handoff_commands:
                task.before_handoff = torch.zeros_like(task.env.drive)
                task.after_handoff = torch.zeros_like(task.env.drive)
                task.handoff_gyro = torch.zeros_like(task.env.rollout_omega)
                task.previous_motor_request = torch.zeros_like(task.env.drive)
            get_dones = task.env._get_dones
            def record_board():
                alive = ~task.cohort_done
                done, timeout = get_dones()
                if local.record_handoff_commands:
                    takeover = alive & task.board_latched & ~task.ever_board
                    task.before_handoff.copy_(torch.where(takeover[:,None],task.previous_motor_request,task.before_handoff))
                    task.after_handoff.copy_(torch.where(takeover[:,None],task.env.drive,task.after_handoff))
                    task.handoff_gyro.copy_(torch.where(takeover[:,None],task.env.rollout_omega,task.handoff_gyro))
                    task.previous_motor_request.copy_(task.env.drive)
                task.ever_board.logical_or_(alive & task.board_latched)
                qualified = alive & task.board_latched & (task.env.phase >= 2)
                task.board_ticks.copy_(torch.where(qualified, task.board_ticks+1, 0))
                task.board_peak.copy_(torch.maximum(task.board_peak, task.board_ticks))
                return done, timeout
            task.env._get_dones = record_board
        SeatedTorqueTask.__init__ = install_board_recorder
    source_path = folder / "train_seated_torque.py"
    entry = source_path.read_text(encoding="utf-8").split('if __name__ == "__main__":',1)[0]
    entry = replace_exact(entry,"from isaaclab.app import AppLauncher","")
    entry = replace_exact(entry,'    AppLauncher.add_app_launcher_args(p)','    p.add_argument("--device", default="cuda:0")')
    entry = replace_exact(entry, 'source = root / "wheelleg-rail-robust-probe-v1.json"',
                          'source = root / _environment_file')
    entry = replace_exact(entry, 'assert fingerprint == "' + profiles["archive"][1] + '"',
                          'if fingerprint != _environment_sha: raise ValueError("Environment SHA-256 mismatch")')
    entry = replace_exact(entry,"from physx_task import WheelLegEnv","from portable_wheelleg import WheelLegEnv")
    entry = replace_exact(entry,'common = dict(task="measured_seated_torque"',
                          f'common = dict(backend="mujoco-warp", environment_profile=_environment_name, observation_mode={local.observation_mode!r}, '
                          f'randomization_profile={local.randomization_profile!r}, task="measured_seated_torque"')
    entry = replace_exact(entry,'    algo = PPO.construct_algorithm(exp.observation, exp, cfg, env.device)',
                          '    if args.updates:\n        cfg["algorithm"].update(learning_rate=7.5e-5, schedule="fixed", gamma=.995)\n'
                          '    minibatches = max(1, cfg["algorithm"]["num_mini_batches"] // _minibatch_scale)\n'
                          '    while _minibatch_scale > 1 and (args.num_envs * cfg["num_steps_per_env"]) % minibatches:\n'
                          '        minibatches -= 1\n'
                          '    cfg["algorithm"]["num_mini_batches"] = minibatches\n'
                          '    common.update(ppo_minibatches=minibatches, ppo_batch_samples=args.num_envs * cfg["num_steps_per_env"] // minibatches)\n'
                          '    algo = PPO.construct_algorithm(exp.observation, exp, cfg, env.device)')
    entry = replace_exact(entry, "    algo.actor.eval()",
                          '    if _fused_adam:\n'
                          '        if not isinstance(algo.optimizer, torch.optim.Adam) or torch.device(env.device).type != "cuda":\n'
                          '            raise ValueError("Fused Adam requires the CUDA Adam path")\n'
                          '        algo.optimizer.defaults.update(fused=True, foreach=False)\n'
                          '        for group in algo.optimizer.param_groups:\n'
                          '            group.update(fused=True, foreach=False)\n'
                          '        for state in algo.optimizer.state.values():\n'
                          '            if "step" in state:\n'
                          '                state["step"] = state["step"].to(env.device)\n'
                          '    if _learning_rate is not None:\n'
                          '        algo.learning_rate = _learning_rate\n'
                          '        for group in algo.optimizer.param_groups:\n'
                          '            group["lr"] = _learning_rate\n'
                          '    common["ppo_learning_rate"] = algo.learning_rate\n'
                          '    common["fused_adam"] = _fused_adam\n'
                          '    algo.actor.eval()')
    entry = replace_exact(entry, 'if args.duration_seconds and args.anchored:',
                          'if (args.duration_seconds or args.resume_status) and args.anchored:')
    if local.night_course and not local.firmware_priority:
        options.error("The night curriculum needs the 2 ms firmware gate")
    if bool(local.firmware_priority)!=bool(local.firmware_header) or (local.firmware_priority and not local.contact_bank):
        options.error("Firmware training requires a priority, exported header and training state bank")
    if local.field_transfer_curriculum or local.board_handoff_priority or local.firmware_priority:
        # Resuming a transfer checkpoint must keep the pilot's reward and entropy coefficient.
        entry = replace_exact(entry, 'gamma=.995, entropy_coef=.001)',
                              'gamma=.995, entropy_coef=.0015)')
        entry = replace_exact(entry, '                    if (args.duration_seconds or args.resume_status) and args.anchored:',
                              '                    if args.duration_seconds and args.anchored:')
    scope = dict(__file__=str(source_path), _stop_file=local.local_stop_file,
                 _fused_adam=local.fused_adam, _minibatch_scale=local.ppo_minibatch_scale,
                 _learning_rate=local.ppo_learning_rate)
    if local.prefix_eval_steps is not None:
        if local.prefix_eval_steps < 1:
            options.error("Prefix evaluation requires a positive step count")
        entry = replace_exact(entry, "range(1, env.max_episode_length+1)",
                              f"range(1, min(env.max_episode_length, {local.prefix_eval_steps})+1)")
    if local.exhaust_evaluation:
        entry = replace_exact(entry, "if exp.cohort_done.all() or (tick>=550 and not exp.ever_handoff.any()):",
                              "if exp.cohort_done.all():")
    if local.record_cases:
        entry = replace_exact(entry, "            report(args.out, result)",
                              '            report(args.out, dict(state="complete", cases=dict(\n'
                              '                supported=(exp.maximum_support>=5).tolist(),\n'
                              '                supported_ticks=exp.maximum_support.tolist(),\n'
                              '                board_handoff=exp.ever_board.tolist() if hasattr(exp,"ever_board") else None,\n'
                              '                board_ticks=exp.board_peak.tolist() if hasattr(exp,"board_peak") else None,\n'
                               '                field_pose=exp.initial_seat.tolist() if hasattr(exp,"initial_seat") else None,\n'
                               '                motor_pre=exp.before_handoff.tolist() if hasattr(exp,"before_handoff") else None,\n'
                               '                motor_post=exp.after_handoff.tolist() if hasattr(exp,"after_handoff") else None,\n'
                               '                gyro_post=exp.handoff_gyro.tolist() if hasattr(exp,"handoff_gyro") else None,\n'
                              '                handed_off=exp.ever_handoff.tolist(), finished=exp.cohort_done.tolist(),\n'
                              '                passed=exp.ever_pass.tolist())), filename="cases.json")\n'
                              "            report(args.out, result)")
        entry = replace_exact(entry, 'def report(out, value):\n    path = out / "status.json"\n'
                              '    pending = out / "status.tmp"',
                              'def report(out, value, filename="status.json"):\n    path = out / filename\n'
                              '    pending = path.with_suffix(".tmp")')
    if local.local_stop_file is not None:
        entry = replace_exact(entry,
                              "            last = elapsed>=args.duration_seconds if args.duration_seconds else update==args.updates",
                              "            last = elapsed>=args.duration_seconds if args.duration_seconds else update==args.updates\n"
                              "            stop_requested = _stop_file.is_file() and not last\n"
                              "            last = last or stop_requested")
        entry = replace_exact(entry, 'state="complete" if last else "running", start_unix=started_wall,\n'
                              '                updated_unix=time.time(), elapsed_s=elapsed, update=update,',
                              'state="paused" if stop_requested else ("complete" if last else "running"), '
                              'start_unix=started_wall,\n'
                              '                updated_unix=time.time(), elapsed_s=elapsed, update=update,')
    if local.local_deadline_unix is not None:
        scope["_deadline_unix"] = local.local_deadline_unix
        anchor = "            last = elapsed>=args.duration_seconds if args.duration_seconds else update==args.updates"
        entry = replace_exact(entry, anchor, anchor + "\n            last = last or time.time() >= _deadline_unix")
    if local.collect_contact_bank or local.contact_bank:
        if local.observation_mode!="board" or (local.collect_contact_bank and local.contact_bank):
            options.error("Choose board input and one handoff operation")
        from handoff_curriculum import HandoffCurriculum, make_bank
        if local.transfer_curriculum or local.field_transfer_curriculum:
            from transfer_curriculum import TransferCurriculum as HandoffCurriculum, make_transfer_bank as make_bank
        if local.field_transfer_curriculum:
            from functools import partial
            from transfer_curriculum import FieldTransferCurriculum as HandoffCurriculum
            make_bank = partial(make_bank, field=True)
        if local.board_handoff_priority:
            from functools import partial
            from transfer_curriculum import BoardHandoffCurriculum
            HandoffCurriculum = partial(BoardHandoffCurriculum, priority=local.board_handoff_priority)
        if local.firmware_priority:
            from functools import partial
            from firmware_gate_curriculum import FirmwareGateCurriculum
            HandoffCurriculum=partial(FirmwareGateCurriculum,header=local.firmware_header,priority=local.firmware_priority)
            if local.night_course:
                from overnight_course import NightCurriculum
                HandoffCurriculum=partial(NightCurriculum,header=local.firmware_header,
                                          priority=local.firmware_priority,course=local.night_course)
        if local.approach_curriculum:
            from transfer_curriculum import ApproachCurriculum as HandoffCurriculum

        preamble = """
    if _collect_bank:
        if args.updates or args.duration_seconds:
            raise ValueError("Contact bank capture is a deterministic rollout")
        bank_result=make_bank(exp,algo.actor,args,check,late=_stability)
        report(args.out,dict(**common,state="complete",**bank_result))
        print("CONTACT_BANK",json.dumps(bank_result),flush=True)
        env.close()
        return
    curriculum=None
    if _bank_path:
        if not (args.updates or args.duration_seconds):
            raise ValueError("Contact bank resets are reserved for training")
        curriculum=HandoffCurriculum(exp,_bank_path,_bank_checkpoint or args.initial,args.seed,stability=_stability)
        ids=(torch.rand(exp.num_envs,device=env.device,generator=curriculum.rng)<curriculum.reset_probability).nonzero(as_tuple=True)[0]
        curriculum.restore(ids)
        exp.step=curriculum.step
        if not args.resume_status:
            with torch.no_grad():
                algo.actor.distribution.std_param.clamp_(min=.015,max=.045)
        common.update(curriculum=_curriculum_label, bank_cases=curriculum.count,
                      transition_reset_probability=curriculum.reset_probability,
                      optimizer_resumed=bool(args.resume_status))
"""
        entry = replace_exact(entry, "\n    obs = exp.observation\n", preamble+"\n    obs = exp.observation\n")
        entry = replace_exact(entry, '            info["snapshots"]=snapshots',
                              '            if curriculum is not None:\n                info["transition_restores"]=curriculum.restores\n'
                              '                if hasattr(curriculum,"counts"): info["transfer_outcomes"]=curriculum.counts()\n'
                              '            info["snapshots"]=snapshots')
        scope.update(_collect_bank=local.collect_contact_bank,_bank_path=local.contact_bank,_bank_checkpoint=None,
                      make_bank=make_bank,HandoffCurriculum=HandoffCurriculum,_stability=local.stability_curriculum,
                      _curriculum_label=("night_"+local.night_course if local.night_course else "firmware_2ms_"+local.firmware_priority if local.firmware_priority else
                                         "board_handoff_"+local.board_handoff_priority if local.board_handoff_priority else
                                         "field_weight_transfer" if local.field_transfer_curriculum else
                                        "settle_into_balance" if local.approach_curriculum else
                                        "weight_transfer" if local.transfer_curriculum else
                                        "stability_handoff" if local.stability_curriculum else "post_load_handoff"))
    reference = (local.rise_reference or folder/"selected_catch.json").resolve()
    reference_sha = hashlib.sha256(reference.read_bytes()).hexdigest()
    entry = replace_exact(entry, "backend=\"mujoco-warp\", environment_profile=_environment_name",
                          "backend=\"mujoco-warp\", rise_reference_sha256=_reference_sha, environment_profile=_environment_name")
    scope["_reference_sha"] = reference_sha
    if local.bank_source_actor:
        if not local.contact_bank:
            options.error("A bank source actor requires a contact bank")
        scope["_bank_checkpoint"] = local.bank_source_actor.resolve()
    if local.recovery_checkpoints:
        from transfer_recovery import commit
        scope["_commit_progress"] = commit
        entry = replace_exact(entry, '                temporary.replace(args.out/"policy.pt")',
                              '                temporary.replace(args.out/"policy.pt")\n'
                              '                if "curriculum" in locals() and hasattr(curriculum,"counts"):\n'
                              '                    info["transfer_outcomes"] = curriculum.counts()\n'
                              '                _commit_progress(args.out, info)')
    exec(compile(entry, str(source_path), "exec"), scope)
    sys.argv = [sys.argv[0],*argv,"--root",str(INPUTS),"--reference",str(reference)]
    args = scope["parse"]()
    if local.require_board_for_transfer and (args.updates or args.duration_seconds):
        options.error("Board transfer alignment is a frozen-rollout diagnostic")
    # Old resume manifests and contact banks predate the field geometry.
    proof_paths = [path for path in (args.resume_status, args.ready_report, local.local_readiness) if path]
    inherited = set()
    if local.contact_bank:
        capture_status = local.contact_bank.parent / "status.json"
        if capture_status.is_file():
            proof_paths.append(capture_status)
        else:
            inherited.add("archive")
    for proof_path in proof_paths:
        proof_data = json.loads(Path(proof_path).read_text(encoding="utf-8"))
        if proof_data.get("rise_reference_sha256", hashlib.sha256((folder/"selected_catch.json").read_bytes()).hexdigest()) != reference_sha:
            options.error(f"Rise reference differs from {proof_path}")
        profile = proof_data.get("environment_profile")
        if profile is None:
            fingerprint = proof_data.get("bundle_sha256", profiles["archive"][1])
            profile = next((key for key, value in profiles.items() if value[1] == fingerprint), None)
        if profile not in profiles:
            options.error(f"Unknown environment in {proof_path}")
        inherited.add(profile)
    if len(inherited) > 1:
        options.error("Readiness or resume evidence comes from conflicting environments")
    name = local.environment or next(iter(inherited), "archive" if local.contact_bank else "field-rear-transfer")
    if inherited and name not in inherited:
        options.error("Selected environment differs from readiness or resume evidence")
    scope.update(_environment_name=name, _environment_file=profiles[name][0], _environment_sha=profiles[name][1])
    if local.model_bundle is not None:
        bundle_path = local.model_bundle.resolve()
        fingerprint = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        if any(json.loads(Path(path).read_text(encoding="utf-8")).get("bundle_sha256") != fingerprint
               for path in proof_paths):
            options.error("Experiment bundle differs from capture or resume provenance")
        scope.update(_environment_file=str(bundle_path), _environment_sha=fingerprint)
    if local.field_training_seconds is not None:
        if (local.field_training_seconds <= 0 or name not in ("field-rear","field-rear-transfer","field-load-v1") or local.contact_bank
                or local.local_budget_seconds is not None or args.updates or args.duration_seconds):
            options.error("Use a single time budget for seated training on the field-rear model")
        args.duration_seconds=local.field_training_seconds
    if local.local_budget_seconds is not None:
        if (local.local_budget_seconds <= 0 or args.updates or args.duration_seconds
                or not local.contact_bank or not local.stability_curriculum or not local.local_readiness):
            options.error("A local time budget requires a qualified stability curriculum")
        args.duration_seconds=local.local_budget_seconds
    if local.local_readiness is not None:
        proof=json.loads(local.local_readiness.read_text(encoding="utf-8"))
        bank_checkpoint=Path(proof["selected_checkpoint"]) if args.resume_status else args.initial
        checkpoint=hashlib.sha256(bank_checkpoint.read_bytes()).hexdigest()
        if (proof["checkpoint_sha256"] != checkpoint or proof["paired_worlds"] != 96
                or proof["selected_complete"] <= 0 or proof["selected_complete"] < proof["baseline_complete"]):
            options.error("The local pairing proof does not qualify this checkpoint")
        scope["_bank_checkpoint"]=bank_checkpoint
    try:
        scope["run"](args)
    except BaseException as exc:
        if args.out.is_dir():
            scope["report"](args.out, dict(state="error", message=str(exc), backend="mujoco-warp"))
        raise


if __name__ == "__main__":
    main()
