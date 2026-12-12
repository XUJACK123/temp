import json
import time

import numpy as np
import torch

from train_pure_rl import save_json


@torch.inference_mode()
def diagnose(actor, root, minute, seed, cuts):
    from whole_seated_dagger import physical_targets

    actor.eval()
    device = next(actor.parameters()).device
    rows = []
    for repeat in range(1, 4):
        folder = root / f"eval_{minute}_{repeat}"
        record = torch.load(folder / "corrections.pt", weights_only=True)
        with np.load(folder / f"seed_{seed}.npz") as archive:
            samples = archive["samples"]
            for lane, cut in enumerate(cuts, 2):
                h = record["history"]
                hist = torch.cat((record["prefix_history"], h[1,:cut-26], h[lane,cut-26:])).to(device)
                raw = np.concatenate((samples[24,:26], samples[1,26:cut], samples[lane,cut:len(hist)]))
                whole, phys = actor.predict(hist[None])
                full_latent, full_hidden = actor.memory(hist[None,:,-32:])
                actor.reset_episode()
                commands, latent = [], []
                for frame in hist:
                    commands.append(actor.actor(frame[None])[0][0].tanh())
                    latent.append(actor.hidden[0,0])
                step = torch.stack(commands)
                applied = record["actions"][lane,cut-26:].to(device)
                at_handoff = record["actions"][1,cut-26].to(device) - applied[0]
                valid = torch.from_numpy((raw[cut:,1] > 0) & (raw[cut:,2] == 0)).to(device)
                truth = physical_targets(raw).to(device)
                differences = (phys[0] - truth).abs()
                support = (truth[:,:2].amin(1) >= .12) & (truth[:,:2].sum(1) >= .55)
                enters = (support[1:] & ~support[:-1]).nonzero().flatten() + 1
                contact = torch.zeros_like(support)
                for idx in enters.tolist():
                    contact[max(idx-3,0):idx+4] = True
                contact &= torch.from_numpy((raw[:,1] > 0) & (raw[:,2] == 0)).to(device)
                _, on, guard, height, belly, other, gr, gl, fr, fl, roll, pitch, wr, wp, upright = raw.T
                criteria = np.stack(((on > 0) & (guard == 0), (belly == 0) & (other == 0),
                                     (np.maximum(gr,gl) <= 8) & (np.minimum(fr,fl) >= .12) & (fr+fl >= .55),
                                     height >= 80, np.maximum(abs(roll),abs(pitch)) <= np.deg2rad(8.),
                                     np.maximum(abs(wr),abs(wp)) <= .5, upright > 0), axis=1)
                in_stance = criteria.all(1)
                teacher = samples[1,:len(raw)]
                teacher_stand = ((teacher[:,1] > 0) & (teacher[:,2] == 0) & (teacher[:,3] >= 80)
                                 & (teacher[:,4:6] == 0).all(1) & (teacher[:,6:8] <= 8).all(1)
                                 & (teacher[:,8:10] >= .12).all(1) & (teacher[:,8:10].sum(1) >= .55)
                                 & (np.abs(teacher[:,10:12]) <= np.deg2rad(8.)).all(1)
                                 & (np.abs(teacher[:,12:14]) <= .5).all(1) & (teacher[:,14] > 0))
                teacher_ticks = np.flatnonzero(teacher_stand & (np.arange(len(raw)) >= cut))
                exits = np.flatnonzero(in_stance[cut:-1] & ~in_stance[cut+1:]) + cut + 1
                names = ("live", "body_contact", "wheel_support", "height", "tilt", "angular_speed", "upright")
                at_teacher_stand = None
                if len(teacher_ticks):
                    idx = teacher_ticks[0]
                    at_teacher_stand = dict(ms=int(raw[idx,0]), student_failed=[n for n,v in zip(names,criteria[idx]) if not v],
                                            height_mm=float(raw[idx,3]), load_bw=raw[idx,8:10].tolist(),
                                            roll_pitch_deg=np.rad2deg(raw[idx,10:12]).tolist(),
                                            rates=raw[idx,12:14].tolist())
                first_exit = None
                if len(exits):
                    idx = exits[0]
                    first_exit = dict(ms=int(raw[idx,0]), lost=[n for n,v in zip(names, criteria[idx]) if not v],
                                      roll_pitch_deg=np.rad2deg(raw[idx,10:12]).tolist(),
                                      rates=raw[idx,12:14].tolist(), load_bw=raw[idx,8:10].tolist())
                rows.append(dict(repeat=repeat, cut_ms=cut*10, live_ticks=int(valid.sum()),
                                 first_stance_exit=first_exit,
                                 at_teacher_stand=at_teacher_stand,
                                 teacher_minus_student_at_handoff=at_handoff.tolist(),
                                 offline_step_max_by_channel=(whole[0]-step).abs().amax(0).tolist(),
                                 hidden_final_max=float((actor.hidden-full_hidden).abs().max()),
                                 hidden_all_ticks_max=float((torch.stack(latent)-full_latent[0]).abs().max()),
                                 actual_cmd_max_by_channel=(applied-step[cut:]).abs()[valid].amax(0).tolist() if valid.any() else None,
                                 mae_near_recontact=differences[contact][:,[0,1,3]].mean(0).tolist() if contact.any() else None,
                                 contact_ticks=int(contact.sum())))
    save_json(root / "diagnosis.json", dict(rows=rows, contact_units=["body_weight","body_weight","m/s"]))


def fit(actor, prefix, run, root, seed, summarize, physics, cuts, *, retention_source=None):
    baseline = json.loads((root / "baseline.json").read_text())["results"]
    if len(baseline) != 3 or sum(r["teacher"]["stand_ms"] >= 1000 for r in baseline) < 2:
        raise ValueError("Teacher baseline incomplete")
    def passes(rows, cut):
        return sum(r["suffix_ms"][str(cut * 10)] >= 1000 for r in rows) >= 2
    boundary = next(c for c in cuts if not passes(baseline, c))
    base = ("track", .35, -.16, False)
    optim = torch.optim.AdamW(actor.parameters(), lr=1e-5, weight_decay=0.)
    bank, log = [], []
    anchors = []
    device = next(actor.parameters()).device
    if retention_source is not None:
        source_record = json.loads((retention_source / "fit.json").read_text())["records"][-1]
        source_minute = source_record["minute"]
        for repeat in range(3):
            folder = retention_source / f"eval_{source_minute}_{repeat+1}"
            record = torch.load(folder / "corrections.pt", weights_only=True)
            with np.load(folder / f"seed_{seed}.npz") as archive:
                frames = archive["samples"]
                for lane, cut in enumerate(cuts, 2):
                    if cut <= boundary:
                        continue
                    trace = np.concatenate((frames[24,:26], frames[1,26:cut], frames[lane,cut:]))
                    trace[:cut+1,-1] = 0
                    row = summarize(trace, np.zeros((len(trace),2)), 24)
                    if row["stand_ms"] < 1000:
                        continue
                    end = int((row["stand_start_ms"] + row["stand_ms"])//10)
                    h = record["history"]
                    seq = torch.cat((record["prefix_history"], h[1,:cut-26], h[lane,cut-26:end-26]))
                    anchors.append((seq[None].to(device), record["actions"][lane,cut-26:end-26].to(device), cut))
        if not anchors:
            raise ValueError("No successful later handoff to retain")
    def rollout(folder, windows, pairs):
        actor.eval()
        actor.reset_episode()
        with torch.inference_mode():
            return run(folder, seed, 24, 26, [(None, 0., 0., False)] + [base]*(len(windows)-1),
                       600, student_windows=windows, paired_decisions=pairs, prefix_actor=prefix)
    def score(trace, cut):
        trace[:cut+1, -1] = 0
        return summarize(trace, np.zeros((len(trace), 2)), 24)["stand_ms"]
    for minute in range(1, 6):
        folder = root / f"collect_{minute}"
        # Lane 2 stays on the student. Rescue lanes share its complete history at the query.
        lags = (1, 3, 6, 12, 24)
        pairs = {boundary: [(1, i) for i in range(2, 3+len(lags))]}
        for i, lag in enumerate(lags, 3):
            pairs[boundary+lag] = [(2, i)]
        windows = [(0, 0), (0, 0), (boundary, 600)] + [(boundary, boundary+l) for l in lags]
        rows = rollout(folder, windows, pairs)
        saved = torch.load(folder / "corrections.pt", weights_only=True)
        hist, act = saved["history"], saved["actions"]
        device = next(actor.parameters()).device
        accepted, label_ends = [], []
        with np.load(folder / f"seed_{seed}.npz") as file:
            s = file["samples"]
            student_score = score(np.concatenate((s[24,:26], s[1,26:boundary], s[2,boundary:])), boundary)
            for lane, lag in [(1, 0), *enumerate(lags, 3)]:
                cut = boundary + lag
                trace = np.concatenate((s[24,:26], s[1,26:boundary], s[2,boundary:cut], s[lane,cut:]))
                trace[:cut+1,-1] = 0
                teacher_result = summarize(trace, np.zeros((len(trace),2)), 24)
                if student_score >= 1000 or teacher_result["stand_ms"] < 1000:
                    continue
                end = cut + 100
                if retention_source is not None:
                    end = int((teacher_result["stand_start_ms"] + min(teacher_result["stand_ms"], 1250))//10)
                obs = torch.cat((saved["prefix_history"], hist[1,:boundary-26],
                                 hist[2,boundary-26:cut-26], hist[lane,cut-26:end-26]))
                bank.append((obs[None].to(device), act[lane,cut-26:end-26].to(device), cut))
                accepted.append(lag)
                label_ends.append(end*10)
        updates = 0
        if not bank:
            raise RuntimeError("No verified action label at the boundary or the sampled student states")
        if bank:
            actor.train()
            started = time.monotonic()
            while time.monotonic() - started < 60:
                group = anchors if anchors and updates % 2 else bank
                sample = updates//2 if anchors else updates
                obs, target, cut = group[sample % len(group)]
                predictions, _ = actor.predict(obs)
                error = (predictions[0,cut:] - target).square().mean()
                optim.zero_grad(set_to_none=True)
                error.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
                optim.step()
                updates += 1
                if updates % 10 == 0:
                    torch.cuda.synchronize()
        item = dict(minute=minute, boundary_ms=boundary*10, student_ms=student_score,
                    rescue_lags=accepted, label_end_ms=label_ends, retention_count=len(anchors), updates=updates)
        log.append(item)
        save_json(root / "fit.json", dict(records=log))
        if minute in (2, 5):
            torch.save(dict(model=actor.state_dict(), physics=physics), root / f"suffix_{minute:02d}.pt")
            tests = []
            for repeat in range(3):
                folder = root / f"eval_{minute}_{repeat+1}"
                rows = rollout(folder, [(0,0)]*2 + [(c,600) for c in cuts],
                               {c:[(1,i+2)] for i,c in enumerate(cuts)})
                with np.load(folder / f"seed_{seed}.npz") as file:
                    s = file["samples"]
                    tests.append(dict(teacher=rows[1], suffix_ms={str(c*10):score(np.concatenate(
                        (s[24,:26], s[1,26:c], s[i+2,c:])), c) for i,c in enumerate(cuts)}))
            item["reviews"] = tests
            save_json(root / "fit.json", dict(records=log))
            if all(passes(tests,c) for c in cuts if c >= boundary):
                break
