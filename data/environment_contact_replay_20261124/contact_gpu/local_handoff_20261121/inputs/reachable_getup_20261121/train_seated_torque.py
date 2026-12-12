"""Train or validate a seated torque-action actor while holding the balance actor fixed."""
import argparse
from collections import deque
import hashlib
import itertools
import json
from pathlib import Path
import time
from isaaclab.app import AppLauncher


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=300)
    p.add_argument("--seed", type=int, default=62780196)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--duration-seconds", type=int, default=0)
    p.add_argument("--ready-report", type=Path)
    p.add_argument("--resume-status", type=Path)
    p.add_argument("--anchored", action="store_true")
    p.add_argument("--reference", type=Path, default=Path("selected_catch.json"))
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.updates < 0 or args.num_envs < 4 or args.duration_seconds < 0:
        p.error("expected a nonnegative budget and at least four worlds")
    if args.updates and args.duration_seconds:
        p.error("choose an update budget or a time budget")
    if args.resume_status:
        checkpoint=json.loads(args.resume_status.read_text())
        if (checkpoint.get("kind")!="saved_torque_ppo" or
                checkpoint.get("sha256")!=hashlib.sha256(args.initial.read_bytes()).hexdigest()):
            p.error("resume status must identify the saved PPO checkpoint")
    elif args.duration_seconds:
        if not args.ready_report:
            p.error("long training requires a passing report for the supplied actor")
        proof = json.loads(args.ready_report.read_text())
        if (proof.get("checkpoint_sha256") != hashlib.sha256(args.initial.read_bytes()).hexdigest()
            or proof.get("fixed_seed_validation_worlds", 0) < 300
            or proof.get("completed_stand_10s", 0) < 16
            or bool(proof.get("anchored", False)) != args.anchored
            or proof.get("state") != "complete"):
            p.error("long training entry requires at least 16 full successes over 300 fresh trials of this actor")
    return args


def report(out, value):
    path = out / "status.json"
    pending = out / "status.tmp"
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + chr(10))
    pending.replace(path)


def run(args):
    import torch
    from rsl_rl.algorithms import PPO
    from fudan_policy import training_config
    from physx_task import WheelLegEnv
    from seated_torque_task import SeatedTorqueTask

    root = args.root.resolve()
    source = root / "wheelleg-rail-robust-probe-v1.json"
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    assert fingerprint == "9405092be87092273e4bfbac727ac247be794ba86f0592776819cb84e7faaad1"
    bundle = json.loads(source.read_text())
    stand = root / "runs_physx_1h/20261121_143711/training/policy.pt"
    stand_sha = hashlib.sha256(stand.read_bytes()).hexdigest()
    assert stand_sha == "10a725beee9e410357d614bdd3c918207cb7a956d2bd6bb295ad94bc10562e96"
    usd = stand.parent / "robot.usda"
    check = hashlib.sha256(args.initial.read_bytes()).hexdigest()
    reference = json.loads(args.reference.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    args.out = args.out.resolve()
    common = dict(task="measured_seated_torque", seed=args.seed, envs=args.num_envs,
                  budget_s=args.duration_seconds or None, checkpoints_initial_sha256=check,
                  bundle_sha256=fingerprint, balance_checkpoint_sha256=stand_sha,
                  reference_height_m=reference["threshold"], reference_delay_s=reference["min_delay"], anchored=args.anchored)
    report(args.out, dict(**common, state="initializing", update=0, updated_unix=time.time()))
    torch.manual_seed(args.seed)
    env = WheelLegEnv(bundle, "nominal", usd, args.num_envs, "balance", args.seed, args.device,
                      getup_progress=True, seated_specialist=False)
    env.ramp_s = bundle["startup_ramp_s"]
    exp = SeatedTorqueTask(env, bundle, stand, args.seed, float(reference["threshold"]), float(reference["min_delay"]), reference if args.anchored else None)
    cfg = training_config(False, args.seed)
    cfg["multi_gpu"] = None
    cfg["obs_groups"]["actor"] = ["torque_history"]
    cfg["actor"]["class_name"] = "seated_torque_task:TorquePolicyMLP"
    cfg["actor"]["distribution_cfg"]["init_std"] = (.055 if args.duration_seconds else .095) if args.anchored else .045
    cfg["algorithm"].update(num_mini_batches=max(4, args.num_envs//128),
        learning_rate=1.5e-4, desired_kl=.002, entropy_coef=.0015, num_learning_epochs=4)
    if (args.duration_seconds or args.resume_status) and args.anchored:
        cfg["algorithm"].update(learning_rate=7.5e-5, schedule="fixed", gamma=.995, entropy_coef=.001)
    algo = PPO.construct_algorithm(exp.observation, exp, cfg, env.device)
    prior = torch.load(args.initial, map_location=env.device, weights_only=True)
    if prior.get("summary", {}).get("kind") == "supervised_seed":
        algo.actor.mlp.load_state_dict(prior["actor"], strict=True)
    else:
        algo.load(prior, {"actor": True, "critic": True, "optimizer": bool(args.resume_status)}, strict=True)
    algo.actor.eval()
    algo.critic.eval()
    obs = exp.observation
    started = time.perf_counter()
    started_wall = time.time()
    try:
        if not (args.updates or args.duration_seconds):
            with torch.inference_mode():
                for tick in range(1, env.max_episode_length+1):
                    obs, _, _, _, _ = exp.step(algo.actor(obs))
                    if tick%50==0:
                        partial = dict(**common, state="evaluating", updated_unix=time.time(), tick=tick,
                            fixed_seed_validation_worlds=args.num_envs, checkpoint_sha256=check,
                            completed_stand_10s=int(exp.ever_pass.sum()), finished=int(exp.cohort_done.sum()),
                            handoffs=int(exp.ever_handoff.sum()), supported_50ms=int((exp.maximum_support>=5).sum()))
                        print("TORQUE_EVAL", json.dumps(partial), flush=True)
                        report(args.out, partial)
                    if exp.cohort_done.all() or (tick>=550 and not exp.ever_handoff.any()):
                        break
            complete = int(exp.ever_pass.sum())
            result = dict(**common, state="complete", updated_unix=time.time(), tick=tick,
                          checkpoint_sha256=check, fixed_seed_validation_worlds=args.num_envs,
                          completed_stand_10s=complete, finished=int(exp.cohort_done.sum()),
                          success_rate=complete/args.num_envs,
                          handoffs=int(exp.ever_handoff.sum()), supported_50ms=int((exp.maximum_support>=5).sum()))
            report(args.out, result)
            print("TORQUE_VALIDATION", json.dumps(result), flush=True)
            return

        # Keep actual startup, applied motor response, score and reset logic unchanged.
        algo.actor.train()
        algo.critic.train()
        updates = itertools.count(1) if args.duration_seconds else range(1, args.updates+1)
        past = deque(maxlen=11)
        past.append(env.episode_counts[2, 1:].tolist())
        metric = "complete_stand_10s"
        upcoming_snapshot=900.
        snapshots=[]
        report(args.out, dict(**common, state="running", start_unix=started_wall,
                          updated_unix=time.time(), elapsed_s=0., update=0, samples=0,
                          success_metric=metric, episodes=dict(getup=dict(finish=0, passed=0))))
        for update in updates:
            begin = time.perf_counter()
            with torch.inference_mode():
                for _ in range(cfg["num_steps_per_env"]):
                    sampled = algo.act(obs)
                    active_residual = env.phase==1
                    obs, reward, done, timeout, _ = exp.step(sampled)
                    if args.duration_seconds and args.anchored:
                        reward = reward - .004 * active_residual * sampled.clamp(-1.,1.).square().sum(-1)
                    algo.process_env_step(obs, reward, done | timeout, {"time_outs": timeout})
                algo.compute_returns(obs)
            torch.cuda.synchronize()
            finish_collecting = time.perf_counter()
            stats = algo.update()
            torch.cuda.synchronize()
            finish = time.perf_counter()
            if not torch.stack([torch.isfinite(p).all() for p in algo.actor.parameters()]).all().item():
                raise FloatingPointError("Actor weight is nonfinite")
            elapsed = finish - started
            current = env.episode_counts[2, 1:].tolist()
            previous = past[0]
            delta = [a-b for a,b in zip(current,previous)]
            passed, failed, timeout = current
            finished = sum(current)
            recent_finished = sum(delta)
            available, total = torch.cuda.mem_get_info()
            last = elapsed>=args.duration_seconds if args.duration_seconds else update==args.updates
            samples = args.num_envs*cfg["num_steps_per_env"]
            info = dict(**common, state="complete" if last else "running", start_unix=started_wall,
                updated_unix=time.time(), elapsed_s=elapsed, update=update, success_metric=metric,
                samples=update*samples, fps=samples/(finish-begin), collection_s=finish_collecting-begin,
                update_s=finish-finish_collecting, device_used_mib=(total-available)/2**20,
                episodes=dict(getup=dict(finish=finished, passed=passed, failed=failed, timeout=timeout,
                    success_rate=passed/finished if finished else None, recent_finished=recent_finished,
                    recent_passed=delta[0], recent_rate=delta[0]/recent_finished if recent_finished else None)),
                handoffs=int(env.counts[2]), max_ready_ms=int(env.peak_ticks[2,1])*10,
                max_unassisted_ms=int(env.peak_ticks[2,0])*10, metrics=stats)
            past.append(current)
            milestone = args.duration_seconds and elapsed>=upcoming_snapshot
            if update==1 or update%10==0 or last or milestone:
                temporary = args.out/"policy.tmp"
                state = algo.save()
                torch.save(state, temporary)
                temporary.replace(args.out/"policy.pt")
                if milestone:
                    name=f"policy_{int(upcoming_snapshot)}s.pt"
                    file=args.out/name
                    tmp=file.with_suffix(".tmp")
                    torch.save(state,tmp)
                    tmp.replace(file)
                    snapshots.append(dict(file=name,update=update,elapsed_s=elapsed))
                    upcoming_snapshot += 900.
            info["snapshots"]=snapshots
            report(args.out, info)
            print("TORQUE_PPO", json.dumps(info, allow_nan=False), flush=True)
            if last:
                break
    finally:
        env.close()


if __name__ == "__main__":
    args = parse()
    if (not args.duration_seconds and not args.updates and args.out.name=="long_torque_validation"
            and args.initial.parent.name=="long_torque_2h30"):
        plan=Path(__file__).with_name("training_budget_3h.json")
        if plan.exists():
            from manage_torque_budget import queue_legacy_extension
            args.initial=queue_legacy_extension(args, plan)
    app = AppLauncher(args).app
    try:
        run(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        if args.out.exists():
            report(args.out, dict(state="error", updated_unix=time.time(), detail=traceback.format_exc()))
        raise
    finally:
        app.close(skip_cleanup=True)
