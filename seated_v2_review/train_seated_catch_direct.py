"""Test a full-range contact actor and continue to a bounded PPO comparison when it helps."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch

from train_board_field import FieldEnv, closed_loop, collect, counts, gpu, new_policy, run_eval, save_checkpoint, setup
from train_pure_rl import save_json, update
from train_seated_catch_short import CatchResidual, ContactWindow, EVAL_SEEDS, compare_snapshot, imitation


class DirectCatch(CatchResidual):
    def actor(self, history, state=None):
        with torch.no_grad():
            original, velocity = self.base.actor(history)
        gate = self.gate(history)[:, None]
        predicted = self.delta(history)
        return torch.lerp(original, predicted, gate), velocity


def supervised(model, optimizer, h, a, iterations, step):
    logits = a.clamp(-.995, .995).atanh()
    rng = torch.Generator(device=h.device).manual_seed(311530 + step)
    for _ in range(iterations):
        ids = torch.randint(len(h), (min(len(h), 512),), device=h.device, generator=rng)
        predicted, _ = model.actor(h[ids])
        error = (predicted.tanh() - a[ids]).square().mean()
        loss = error + .035 * torch.nn.functional.smooth_l1_loss(predicted, logits[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.delta.parameters(), 1.)
        optimizer.step()


@torch.no_grad()
def label_metrics(model, h, a):
    error = (model.actor(h)[0].tanh() - a).square()
    return dict(mse=float(error.mean()), channel_rmse=error.mean(0).sqrt().cpu().tolist())


def order(rows):
    return (sum(x["after300"] for x in rows), min(x["after100"] for x in rows),
            sum(x["after100"] for x in rows), sum(sum(x["candidate_ms"]) for x in rows))


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    progress = json.loads((args.refined / "search.json").read_bytes())
    if progress["state"] != "complete":
        raise ValueError("The previous action search must be complete")
    digest = hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest()
    correction = torch.load(args.refined / "training_corrections.pt", map_location="cuda", weights_only=True)
    source = torch.load(args.parent, map_location="cuda", weights_only=True)
    if (source["plant_sha256"] != digest or correction["plant_sha256"] != digest or correction["seed"] in EVAL_SEEDS):
        raise ValueError("Expected independent recorded labels for the same frozen plant")
    factory = setup(args.inputs, args.out)
    anchor = new_policy().eval()
    anchor.load_state_dict(source["model"])
    h, a = correction["history"].float(), correction["action"].float()
    bank = correction["train_root"]
    contacts = bank["history"].flatten(1)
    held = [torch.load(args.held / f"hold_candidates_{seed}.pt", map_location="cuda", weights_only=True)["captured"]
            for seed in EVAL_SEEDS]
    state = dict(state="running", stage="reproducing_old_head", worlds=args.worlds, update=0,
                 contact_seed=correction["seed"], labels=len(h), test=[], training=[])

    def status(**fields):
        state.update(fields, updated_unix=time.time())
        save_json(args.out / "status.json", state)
        print(json.dumps({key: value for key, value in state.items() if key not in ("test", "training")}), flush=True)

    def evaluations(net):
        return [compare_snapshot(factory, root, seed, anchor, net) for root, seed in zip(held, EVAL_SEEDS, strict=True)]

    status()
    torch.manual_seed(311511)
    old = CatchResidual(anchor, h, contacts).cuda()
    imitation(old, h.half(), a.half())
    old_row = dict(step="old_head_120", labels=label_metrics(old, h, a), rows=evaluations(old))
    state["test"].append(old_row)
    torch.manual_seed(311511)
    net = DirectCatch(anchor, h, contacts).cuda()
    optimizer = torch.optim.AdamW(net.delta.parameters(), lr=4e-4, weight_decay=1e-4, fused=True)
    best = None
    best_state = None
    for begin, end in ((0, 80), (80, 240), (240, 600), (600, 1000)):
        status(stage="direct_head_test", supervised_updates=begin)
        supervised(net, optimizer, h, a, end - begin, begin)
        rows = evaluations(net)
        fit = label_metrics(net, h, a)
        item = dict(step=end, labels=fit, rows=rows)
        state["test"].append(item)
        rank = (*order(rows), -fit["mse"])
        if best is None or rank > best:
            best, best_state = rank, deepcopy(net.state_dict())
        print(f"BC {end} {fit['mse']:.6f} " + " ".join(f"{r['after100']}/{r['n']} {r['longest_ms']}ms" for r in rows), flush=True)
    net.load_state_dict(best_state)
    base = evaluations(net)
    if not all(r["after100"] >= 2 for r in base):
        status(state="stopped", stage="direct_head_nominal_gate_not_met", selected=base)
        return
    anchors = torch.zeros(48, device="cuda")
    frozen = closed_loop(anchor)

    def stance(history, env):
        anchors.copy_(torch.maximum(anchors, net.gate(history.half().float())))
        return frozen(history, env)

    status(stage="standing_preflight", selected=base)
    standing = run_eval(factory, stance, 281211, [0, 1] * 24, 1200, wheel_stiction=False, done_check_every=8)
    if counts(standing)["stand10"] < 44 or bool((anchors > 0).any()):
        status(state="stopped", stage="standing_preflight_failed", stance=counts(standing))
        return
    save_checkpoint(args.out / "initial.pt", dict(model=net.state_dict(), plant_sha256=digest, kind="direct_catch_v1"))
    torch.manual_seed(311629)
    optimizer = torch.optim.Adam((x for x in net.parameters() if x.requires_grad), lr=3e-5, fused=True)

    def training_env(worlds):
        return ContactWindow(factory, worlds, 311633, "B", {3: bank},
                             course=(0, 0, 0, 100, 0), stress="light", wheel_stiction=False)

    worlds = args.worlds
    env = training_env(worlds)
    finish = time.time() + 60. * args.minutes
    index = hot = 0
    best = order(base)
    selected = dict(model=net.state_dict(), optimizer=optimizer.state_dict(), update=0,
                    kind="direct_catch_v1", plant_sha256=digest, actor_input=160)
    save_checkpoint(args.out / "best.pt", selected)
    status(stage="short_ppo", start_unix=time.time(), deadline_unix=finish, update=index, worlds=worlds,
           stance_preserved=counts(standing)["stand10"])
    try:
        while time.time() < finish:
            started = time.monotonic()
            sample = collect(env, net, 64, 50)
            enabled = int(sample[7].sum())
            loss = update(net, optimizer, sample, min(16384, max(2048, worlds // 4)), 3e-5)
            del sample
            torch.cuda.synchronize()
            index += 1
            row = dict(model=net.state_dict(), optimizer=optimizer.state_dict(), update=index, kind="direct_catch_v1",
                       actor_input=160, plant_sha256=digest)
            save_checkpoint(args.out / "latest.pt", row)
            info = gpu()
            status(stage="short_ppo", update=index, gpu=info, loss=loss,
                   effective_steps_s=enabled / (time.monotonic() - started))
            hot = hot + 1 if info.get("temperature_c", 0) >= 85 else 0
            if hot >= 3 and worlds > args.thermal_fallback:
                env.e.close()
                del env
                torch.cuda.empty_cache()
                worlds = args.thermal_fallback
                env = training_env(worlds)
                hot = 0
                status(worlds=worlds)
            if index % 4 and time.time() < finish:
                continue
            status(stage="freeze_evaluation")
            rows = evaluations(net)
            state["training"].append(dict(update=index, rows=rows))
            rank = order(rows)
            if rank > best:
                best = rank
                save_checkpoint(args.out / "best.pt", row)
            status(last_evaluation=rows)
    finally:
        env.e.close()
    torch.cuda.empty_cache()
    saved = torch.load(args.out / "best.pt", map_location="cuda", weights_only=True)
    net.load_state_dict(saved["model"])
    status(stage="final_standing", best_update=saved["update"])
    after = run_eval(factory, closed_loop(net), 281211, [0, 1] * 24, 1200, wheel_stiction=False, done_check_every=8)
    retained = sum(x >= 10000 and y >= 10000 for x, y in zip(standing["upright_ms"], after["upright_ms"], strict=True))
    final = evaluations(net)
    save_json(args.out / "final.json", dict(best_update=saved["update"], stood10_retained=retained, cases=final))
    status(state="complete", stage="complete", deadline_unix=None, final=final, standing_retained=retained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "parent", "held", "refined", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--worlds", type=int, default=73728)
    parser.add_argument("--thermal-fallback", type=int, default=36864)
    parser.add_argument("--minutes", type=float, default=15.)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
