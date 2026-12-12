"""Audit a frozen student against its teacher on shared full-seat initial states."""

import argparse
import hashlib
from pathlib import Path

import torch

from diagnose_student_load_transfer import DIAGNOSTIC_SEED, physical_row
from probe_seated_contact_mpc import restore, snapshot
from probe_student_catch_transfer import continuous_ms, rollout, supported, worlds
from train_board_field import new_policy, save_checkpoint, setup
from train_pure_rl import save_json
from train_recover_ppo import PLANT, POLICY


ARMS = {
    "parent_305": (0, ()),
    "student_27": (0, ()),
    "teacher_tape": (140, tuple(range(6))),
    "teacher_to_200": (20, tuple(range(6))),
    "teacher_to_620": (62, tuple(range(6))),
    "teacher_to_900": (90, tuple(range(6))),
    "teacher_hips_to_200": (20, (0, 3)),
    "teacher_knees_to_200": (20, (1, 4)),
    "teacher_wheels_to_200": (20, (2, 5)),
}
POSE_REVIEW_TICKS = (10, 11, 13, 15, 17, 19, 20, 30, 62, 85, 90, 98, 110)


def load_model(path, expected_update=None):
    checkpoint = torch.load(path, weights_only=True, map_location="cuda")
    if expected_update is not None and checkpoint["update"] != expected_update:
        raise ValueError(f"Expected update #{expected_update} in {path}")
    model = new_policy()
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def successful_rows(trace):
    wheel = trace[:, :, 25:27]
    good = ((trace[:, :, 34] == 0) & (trace[:, :, 27:29] == 0).all(2)
            & (trace[:, :, 29] >= .015) & (wheel.amin(2) >= .12) & (wheel.sum(2) >= .55))
    return continuous_ms(good)


def first(mask):
    return torch.where(mask.any(0), (mask.long().argmax(0) + 1) * 10, -1)


def scores(trace, initial, case_ids):
    case = trace[:, case_ids]
    stopped = case[:, :, 34] != 0
    lift = (~stopped & (case[:, :, 27] == 0) & (case[:, :, 29] >= .020))
    stop_at = first(stopped)
    lift_at = first(lift)
    holds = successful_rows(case)
    hip = case[:, :, [7, 10]]
    delta = torch.rad2deg(hip - initial[case_ids][:, [7, 10]])
    q = case[:, :, [7, 8, 10, 11]]
    q0 = initial[case_ids][:, [7, 8, 10, 11]]
    timing = {}
    for tick in POSE_REVIEW_TICKS:
        row = case[tick - 1]
        changes = torch.rad2deg(q[tick - 1] - q0)
        midpoint = lambda values: [round(float(x), 4) for x in values.median(0).values]
        timing[str(tick * 10)] = dict(
            q_change_deg=midpoint(changes), wheel_gap_mm=midpoint(1000 * row[:, 30:32]),
            wheels=midpoint(row[:, 25:27]), hip_margin_deg=midpoint(torch.rad2deg(row[:, 32:34])),
            height_mm=round(float(row[:, 29].median()) * 1000., 2),
            command=midpoint(row[:, 35:41]), applied=midpoint(row[:, 47:53]),
            delayed=midpoint(row[:, 53:59]), stop_n=int(stopped[tick - 1].sum()))
    first_flags = case[(stop_at.clamp_min(10) // 10) - 1, torch.arange(len(stop_at)), 34].long()
    return dict(n=len(case_ids), lift=int(lift.any(0).sum()), low100=int((holds >= 100).sum()),
                low200=int((holds >= 200).sum()), longest_ms=int(holds.max()),
                hip_stop=int(((first_flags & 1) != 0).sum()),
                stop_ms=stop_at.tolist(), lift_ms=lift_at.tolist(), support_ms=holds.tolist(),
                peak_right_hip_before_stop_deg=float(delta[:, :, 0].masked_fill(stopped, -torch.inf).amax(0).median()),
                medians=timing)


def replay(factory, parent, student, seed, tape, focus):
    n = tape.shape[1]
    start = worlds(factory, n, seed)
    stack = worlds(factory, n * len(ARMS), seed)
    try:
        for _ in range(150):
            if bool(((start.e.phase > 0) | start.done).all()):
                break
            start.step(start.zero, 1500)
        if not bool(((start.e.phase > 0) & (start.elapsed == 0)).all()):
            raise RuntimeError("Seated pre-enable states did not settle")
        original = start.e.qpos.clone()
        idx = stack.ids % n
        restore(stack, stack.ids, snapshot(start, start.ids), idx)
        action_template = stack.zero.reshape(len(ARMS), n, 6)
        histories = []
        for tick in range(len(tape)):
            obs = stack.history.flatten(1).half().float()
            action = student.actor(obs)[0].tanh().reshape_as(action_template)
            action[0] = parent.actor(obs[:n])[0].tanh()
            for k, (cutoff, channels) in enumerate(ARMS.values()):
                if tick < cutoff:
                    action[k][:, channels] = tape[tick][:, channels]
            requested = action.flatten(0, 1)
            stack.step(requested, 1500)
            histories.append(torch.cat((physical_row(stack), requested, requested,
                                        stack.e.drive, stack.e.motor_response.value), 1).cpu())
        traces = torch.stack(histories).reshape(len(tape), len(ARMS), n, -1)
        result = {}
        for name, trace in zip(ARMS, traces.unbind(1), strict=True):
            result[name] = dict(all=scores(trace, original.cpu(), list(range(n))),
                                focus=scores(trace, original.cpu(), focus))
        return result, traces
    finally:
        stack.e.close()
        start.e.close()


def label_fit(campaign, parent, student):
    data = torch.load(campaign / "diagnostic/labels.pt", weights_only=True, map_location="cuda")
    x, wanted = data["x"].float(), data["y"].float()
    age_ms = (3000. * x[:, -1]).round().long()
    mean_305 = parent.actor(x)[0]
    mean_27 = student.actor(x)[0]
    actions_305, actions_27 = mean_305.tanh(), mean_27.tanh()
    result = {}
    for begin, end in ((0, 200), (200, 400), (400, 800), (800, 1200)):
        mask = (age_ms >= begin) & (age_ms < end)
        if not mask.any():
            continue
        mae = lambda values: [round(float(x), 4) for x in (values[mask] - wanted[mask]).abs().mean(0)]
        count = lambda values: [round(float(x), 4) for x in values[mask].float().mean(0)]
        result[f"{begin}_{end}"] = dict(frames=int(mask.sum()), parents=int(data["parents"][mask].unique().numel()),
            mae_305=mae(actions_305), mae_27=mae(actions_27),
            mean_target=count(wanted), mean_305=count(actions_305), mean_27=count(actions_27),
            opposite_305=count((actions_305 * wanted < 0) & (wanted.abs() > .15)),
            opposite_27=count((actions_27 * wanted < 0) & (wanted.abs() > .15)),
            derivative_27=count(1. - actions_27.square()))
    return result


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest() != PLANT:
        raise ValueError("Unexpected frozen physics")
    if hashlib.sha256(args.anchor.read_bytes()).hexdigest() != POLICY:
        raise ValueError("Unexpected #305")
    factory = setup(args.inputs, args.out)
    parent = load_model(args.anchor)
    student = load_model(args.campaign / "short/last.pt", 27)
    record = dict(state="reading_saved_teacher", training_labels=label_fit(args.campaign, parent, student))
    save_json(args.out / "summary.json", record)
    diagnostic = args.previous / "diagnostic"
    prefix = torch.load(diagnostic / "baseline.pt", weights_only=True, map_location="cpu")["trace"][:, :, 41:47]
    for start in (5, 10):
        saved = torch.load(diagnostic / f"paired_{start:03}.pt", weights_only=True, map_location="cpu")["correction"]
        focus = (successful_rows(saved) >= 100).nonzero().flatten().tolist()
        tape = torch.cat((prefix[:start], saved[:, :, 41:47])).cuda()
        results, traces = replay(factory, parent, student, DIAGNOSTIC_SEED, tape, focus)
        key = f"recorded_{start * 10}"
        record[key] = dict(seed=DIAGNOSTIC_SEED, cases=focus, metrics=results)
        save_checkpoint(args.out / f"{key}.pt", dict(arms=list(ARMS), cases=focus, traces=traces))
        save_json(args.out / "summary.json", record)
        print(key, {name:[row["all"]["lift"], row["all"]["low100"], row["focus"]["longest_ms"]]
                    for name, row in results.items()}, flush=True)
    # Regenerate live teacher commands on an actual fully simulated trajectory.
    record["state"] = "live_teacher"
    save_json(args.out / "summary.json", record)
    start = 10
    online = rollout(factory, parent, args.sources, DIAGNOSTIC_SEED, start, prefix.shape[1])
    focus = (continuous_ms(online["holds"]) >= 100).nonzero().flatten().tolist()
    if focus:
        n = prefix.shape[1]
        records, traces = replay(factory, parent, student, DIAGNOSTIC_SEED, online["actions"][:140], focus)
        actual = online["trace"][:140].cpu()
        duplicate = torch.cat((actual, online["actions"][:140].cpu().repeat(1,1,4)), 2)
        initial = actual[0, :, :13]
        records["online_teacher"] = dict(all=scores(duplicate, initial, list(range(n))),
                                          focus=scores(duplicate, initial, focus))
        for row in records["online_teacher"].values():
            for sample in row["medians"].values():
                sample.pop("applied")
                sample.pop("delayed")
        record["live_100"] = dict(seed=DIAGNOSTIC_SEED, cases=focus, metrics=records)
        save_checkpoint(args.out / "live_100.pt", dict(arms=list(ARMS), cases=focus, traces=traces, actual=actual))
        print("live_100", {name:[row["all"]["lift"], row["all"]["low100"], row["focus"]["longest_ms"]]
                          for name, row in records.items()}, flush=True)
    else:
        record["live_100"] = dict(seed=DIAGNOSTIC_SEED, cases=[], metrics={})
    record["state"] = "complete"
    save_json(args.out / "summary.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "anchor", "sources", "campaign", "previous", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()