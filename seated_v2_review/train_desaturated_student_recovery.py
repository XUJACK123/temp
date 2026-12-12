"""Short supervised training and paired tests before spending another PPO budget."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from diagnose_student_load_transfer import load_planner, scheduled
from probe_student_catch_transfer import continuous_ms, rollout, supported, worlds
from replay_student_27_transfer import load_model
from train_board_field import closed_loop, counts, gpu, run_eval, save_checkpoint, setup
from train_pure_rl import save_json
from train_recover_ppo import ANCHOR, PLANT, POLICY, qualifies
from train_student_load_transfer import DEV, HELD, anchor_labels, review, run_stage


TRAIN_SEEDS = (310503, 310521, 310537, 310559)
TEACH_WINDOWS = ((80, 100), (62, 100), (38, 100), (10, 100))
INTERVALS = (0, 120, 220, 620, 900, 1200)
ENCODER_STEPS = (180, 600, 1400)


def actor_fit(net, optimizer, x, target, keep_x, keep_logits, nsteps, status, step):
    elapsed_ms = (3000. * x[:, -1]).round().long()
    phases = [((elapsed_ms >= a) & (elapsed_ms < b)).nonzero().flatten()
              for a, b in zip(INTERVALS[:-1], INTERVALS[1:], strict=True)]
    phases = [group for group in phases if len(group)]
    if not phases:
        raise ValueError("No eligible teacher observations")
    raw = torch.atanh(target.clamp(-.98, .98))
    began = time.monotonic()
    started = step
    for i in range(nsteps):
        sample = torch.cat([g[torch.randint(len(g), (64,), device=x.device)] for g in phases])
        anchor_ix = torch.randint(len(keep_x), (256,), device=x.device)
        mean, _ = net.actor(x[sample])
        anchor_mean, _ = net.actor(keep_x[anchor_ix])
        predict = mean.tanh()
        # Match the requested direction without multiplying the supervised gradient by tanh's derivative.
        loss = F.smooth_l1_loss(mean, raw[sample], beta=.5) + .25 * F.smooth_l1_loss(predict, target[sample], beta=.15)
        keep = keep_logits[anchor_ix]
        loss += .55 * F.smooth_l1_loss(anchor_mean, keep, beta=.5)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        optimizer.step()
        step += 1
        if step % 100 == 0 or i == nsteps - 1:
            elapsed = time.monotonic() - began
            left = elapsed * max(0, nsteps - step + started) / max(1, step - started)
            status(state="supervised_fit", supervised_step=step, loss=float(loss.detach()),
                   projected_net_end_unix=time.time() + left)
    return step


@torch.no_grad()
def teacher_fit(net, x, y):
    action = net.actor(x)[0].tanh()
    age = (3000. * x[:, -1]).round().long()
    early = age < 200
    if not early.any():
        raise ValueError("Missing early teacher observations")
    return dict(mae=[round(float(v), 4) for v in (action[early] - y[early]).abs().mean(0)],
                wrong_sign=[round(float(v), 4) for v in ((action[early] * y[early] < 0)
                      & (y[early].abs() > .15)).float().mean(0)],
                labels=len(y))


@torch.no_grad()
def mixed_teacher(factory, net, anchor, sources, seed, begin, cutoff, cases=36):
    """Replay the teacher prefix, insert short student bursts, and keep demonstrably supported tails."""
    env = worlds(factory, cases, seed)
    planner, controls = load_planner(factory, env, sources)
    controller = closed_loop(anchor)
    student = closed_loop(net)
    history, commands, queried, load, student_exposure = [], [], [], [], []
    try:
        for _ in range(150):
            if bool(((env.e.phase > 0) | env.done).all()):
                break
            env.step(env.zero, 1500)
        if not bool(((env.e.phase > 0) & (env.elapsed == 0)).all()):
            raise RuntimeError(f"Unavailable seated start for deferred handback seed {seed}")
        for tick in range(145):
            obs = env.history.flatten(1)
            active = (env.e.phase > 0) & ~env.done
            # Three policy steps in every ten during the intervention window, staggered by case.
            expose = active & (tick >= begin) & (tick < cutoff) & (((env.ids // 3 + tick) % 10) < 3)
            if expose.any():
                planner.committed[expose] = -planner.horizon
            request = scheduled(env, controller(obs, env), planner, controls) if tick < 117 else controller(obs, env)
            action = torch.where(expose[:, None], student(obs, env), request)
            history.append(obs.clone())
            commands.append(request.clone())
            queried.append(active)
            student_exposure.append(expose)
            env.step(action, 1500)
            load.append(supported(env))
        rows = torch.stack(history)
        labels = torch.stack(commands)
        active = torch.stack(queried)
        holds = torch.stack(load)
        exposures = torch.stack(student_exposure)
        duration = continuous_ms(holds)
        # When 100 ms is rare, admit a separately counted sustained 50 ms approach for fitting.
        # Promotion still evaluates full seated 100/200 ms with student-only controls.
        good = duration >= 50
        selected_t = torch.arange(len(holds), device=env.device)
        valid = active & good[None, :] & (selected_t[:, None] >= max(0, begin - 3))
        valid &= (selected_t[:, None] < 117)
        # Prefer observations immediately after student actions. The actual teacher is queried on those states.
        visited = exposures.long().cumsum(0) > 0
        valid &= visited
        return (rows[valid][::2], labels[valid][::2],
                dict(seed=seed, start_ms=begin * 10, end_ms=cutoff * 10,
                     exposed_cases=int(exposures.any(0).sum()), exposure_frames=int(exposures.sum()),
                     support50=int(good.sum()), support100=int((duration >= 100).sum()),
                     maximum_ms=int(duration.max()), labels=int(valid.sum()) // 2))
    finally:
        planner.close()
        env.e.close()


@torch.no_grad()
def coherent_teacher(factory, anchor, sources, out, status):
    """Keep one early correction timing and include the previously unlabeled first 100 ms."""
    hx, ay, rows = [], [], []
    for seed in (310607, 310621):
        status(state="coherent_collect", source_seed=seed)
        trace = rollout(factory, anchor, sources, seed, 10, 48)
        durations = continuous_ms(trace["holds"])
        q = trace["trace"]
        lift = (q[:, :, 29] >= .020) & (q[:, :, 27:29] == 0).all(2) & (q[:, :, 34] == 0)
        full = (durations >= 100)
        actual = int(full.sum())
        use = full | (lift.any(0) & (durations >= 20))
        n = 0
        for j in use.nonzero().flatten().tolist():
            row = trace["holds"][:, j]
            if full[j]:
                until = int(row.unfold(0, 11, 1).all(1).long().argmax()) + 11
            else:
                until = min(112, int(torch.where(row)[0][-1]) + 1)
            x = trace["history"][:until:2, j]
            a = trace["actions"][:until:2, j]
            if len(x):
                hx.append(x.half().cpu())
                ay.append(a.half().cpu())
                n += len(x)
        result = dict(seed=seed, successes100=actual, useful=int(use.sum()), labels=n,
                      by_seat=[int(full[i::3].sum()) for i in range(3)],
                      max_support_ms=int(durations.max()))
        rows.append(result)
        save_json(out / "coherent_sources.json", rows)
        status(source_results=rows)
        print("coherent", result, flush=True)
    if not hx:
        raise RuntimeError("Neither full-seat teacher run reached useful support")
    x, y = torch.cat(hx), torch.cat(ay)
    save_checkpoint(out / "coherent_labels.pt", dict(x=x, y=y))
    return x.cuda().float(), y.cuda().float()

def promising(reviewed):
    return all(sum(pose["low100"] >= 3 for pose in batch["poses"]) >= 2 for batch in reviewed["seated"])


def score(reviewed):
    rows = [batch["score"] for batch in reviewed["seated"]]
    return tuple(sum(row[key] for row in rows) for key in ("low200", "low100", "lift")) + (
        -sum(sum(bool(bits) for bits in row["raw"]["stop_bits"]) for row in reviewed["seated"]),)


def run(args):
    if hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest() != PLANT:
        raise ValueError("Unexpected frozen physics")
    if hashlib.sha256(args.anchor.read_bytes()).hexdigest() != POLICY:
        raise ValueError("Unexpected #305 anchor")
    args.out.mkdir(parents=True, exist_ok=True)
    supervised = args.out / "supervised"
    supervised.mkdir(exist_ok=True)
    state = dict(worlds=args.worlds, phase="supervised", started_unix=time.time(), update=0)

    def status(**fields):
        state.update(fields, updated_unix=time.time(), gpu=gpu())
        save_json(args.out / "status.json", state)

    try:
        status(state="baseline_evaluation")
        factory = setup(args.inputs, args.out)
        anchor = load_model(args.anchor)
        net = load_model(args.campaign / "short/last.pt", 27)
        net.encoder.requires_grad_(False)
        net.speed_head.requires_grad_(False)
        data = torch.load(args.campaign / "diagnostic/labels.pt", weights_only=True, map_location="cuda")
        x0, y0 = data["x"].float(), data["y"].float()
        if args.coherent:
            x0, y0 = coherent_teacher(factory, anchor, args.sources, supervised, status)
        keep_x, _ = anchor_labels(factory, anchor)
        with torch.no_grad():
            keep_logits = anchor.actor(keep_x)[0]
        original = json.loads((args.campaign / "baseline.json").read_bytes())
        status(state="supervised_fit", baseline_teacher_fit=teacher_fit(net, x0, y0), supervised_step=0)
        if args.coherent:
            net.encoder[2].requires_grad_(True)
            opt = torch.optim.AdamW([{"params": net.action_head.parameters(), "lr": 4e-4},
                                     {"params": net.encoder[2].parameters(), "lr": 8e-5}], fused=True)
        else:
            opt = torch.optim.AdamW(net.action_head.parameters(), lr=4e-4, fused=True)
        best_score, best_path = None, supervised / "best.pt"
        step = 0
        passed = False
        x, y = x0, y0

        def check_candidate():
            nonlocal best_score
            status(state="evaluating", supervised_step=step)
            result = review(factory, net, DEV, full=False)
            save_json(supervised / f"review_{step:04d}.json", result)
            fit_metrics = teacher_fit(net, x0, y0)
            outcome = (*score(result), -sum(fit_metrics["mae"]))
            if best_score is None or outcome > best_score:
                best_score = outcome
                save_checkpoint(best_path, dict(model=net.state_dict(), supervised_step=step, review=result))
            status(state="supervised_review", frozen_update=step, fit=fit_metrics,
                   seated=[row["score"] for row in result["seated"]])
            print(step, outcome, fit_metrics, flush=True)
            if not promising(result):
                return False
            stand = run_eval(factory, closed_loop(net), ANCHOR, [0, 1] * 24, 1200, wheel_stiction=False)
            standing = counts(stand)
            result.update(standing=standing, standing_raw=stand)
            save_json(supervised / f"review_{step:04d}.json", result)
            status(standing10=standing["stand10"])
            if standing["stand10"] < 44:
                return False
            save_checkpoint(supervised / "promoted.pt", dict(model=net.state_dict(), supervised_step=step))
            return True

        for target in ENCODER_STEPS:
            step = actor_fit(net, opt, x, y, keep_x, keep_logits, target - step, status, step)
            if check_candidate():
                passed = True
                break

        if not passed:
            # Keep the established PPO input distribution. Give just the last encoder layer room to adapt.
            net.load_state_dict(torch.load(best_path, map_location="cuda", weights_only=True)["model"])
            net.encoder[2].requires_grad_(True)
            opt = torch.optim.AdamW([{"params": net.action_head.parameters(), "lr": 2e-4},
                                     {"params": net.encoder[2].parameters(), "lr": 4e-5}], fused=True)
            rounds = []
            for seed, (begin, end) in zip(TRAIN_SEEDS, TEACH_WINDOWS, strict=True):
                status(state="relabeling", relabel_round=len(rounds) + 1,
                       handback_ms=begin * 10, supervised_step=step)
                nx, ny, details = mixed_teacher(factory, net, anchor, args.sources, seed, begin, end)
                rounds.append(details)
                save_json(supervised / "relabel.json", rounds)
                status(relabel=details)
                print("relabel", details, flush=True)
                if len(nx):
                    x, y = torch.cat((x, nx)), torch.cat((y, ny))
                step = actor_fit(net, opt, x, y, keep_x, keep_logits, 350, status, step)
                if check_candidate():
                    passed = True
                    break
        if not passed:
            status(state="supervised_complete", reason="supervised_catch_gate", finished_unix=time.time())
            return
        save_checkpoint(supervised / "ppo_labels.pt", dict(x=x.cpu(), y=y.cpu()))
        net.encoder.requires_grad_(False)
        net.speed_head.requires_grad_(False)
        status(state="evaluating", phase="short", update=0, frozen_update=None, standing10=None)
        seated_start = review(factory, net, DEV, full=True, original=original)
        learned = run_stage(args, factory, anchor, (x, y), status, "short", net, original,
                            initial_review=seated_start)
        status(short_finished_unix=time.time())
        if learned is None or not qualifies(learned):
            status(state="short_complete", reason="development_gate", finished_unix=time.time())
            return
        status(state="held_out")
        baseline_held = review(factory, anchor, HELD, full=True)
        held = review(factory, net, HELD, full=True, original=baseline_held)
        save_json(args.out / "held_out.json", held)
        if not qualifies(held):
            status(state="short_complete", reason="held_out_gate", finished_unix=time.time())
            return
        status(state="long_starting", phase="long", remaining_net_seconds=args.long_seconds)
        run_stage(args, factory, anchor, (x, y), status, "long", net, original)
        status(state="long_complete", finished_unix=time.time())
    except Exception as error:
        status(state="failed", error=str(error), finished_unix=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "anchor", "sources", "campaign", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--coherent", action="store_true")
    parser.add_argument("--worlds", type=int, default=73728)
    parser.add_argument("--short-seconds", type=int, default=1800)
    parser.add_argument("--long-seconds", type=int, default=3600)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()