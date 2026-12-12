"""Label recoverable states actually reached by the learner, with matched physics replays."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from hero_capture_balance_1208 import CaptureBalance
from hero_grounded_wm import model_state
from hero_standing_feedback_1208 import state as balance_state
from probe_hero_grounded_handoff import configure, load_balance
from probe_hero_handoff_gate import SNAPSHOT_FIELDS
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json
from train_support_handoff import StandingHandoff
from train_support_reward_ab import BLEND_TICKS, blend_support, still_live
from train_support_transition import checkpoint_loader, preparation_scale, projection, transition_command
from warp_support_reward import dual_support


SEEDS = (516011, 516013, 516017)
REPLAY_STEPS = 290
PROFILES = (
    ("learner", (1., 11., 0., -12.)),
    ("learner_repeat", (1., 11., 0., -12.)),
    ("slow", (.9, 13., 42., -12.)),
    ("slow_strong", (1.25, 11., 42., -14.)),
    ("medium", (1.15, 11., 65., -12.)),
    ("medium_smooth", (1.15, 19., 65., -10.)),
    ("firm_shallow", (1.35, 13., 57., -19.)),
    ("firm_deep", (1.35, 13., 66., -6.)),
)
LATE_PROFILES = (*PROFILES[:2], ("soft_hold", (.82,5.,20.,-7.)), ("firm_hold", (1.2,7.,24.,-12.)),
                 ("catch_higher", (1.02,9.,35.,-5.)), ("rise_slow", (1.15,13.,45.,-13.)),
                 ("direct_soft_hold", (.82,5.,20.,-7.)), ("direct_firm_hold", (1.2,7.,24.,-12.)),
                 ("early_handoff_103", PROFILES[0][1]))


class ClosedLoop:
    def __init__(self, env, parent, actor, streak=None, blend=None, *, early_start_ms=None):
        self.parent, self.actor = parent, actor
        self.early_start_ms = early_start_ms
        self.handoff = StandingHandoff(env.ids)
        self.streak = torch.zeros_like(env.ids) if streak is None else streak
        self.blend = torch.zeros_like(env.ids) if blend is None else blend

    def read(self, env):
        physical = model_state(env)
        live = still_live(env)
        self.streak, self.blend = blend_support(physical, live, self.streak, self.blend)
        scale = self.handoff.scale(physical, live & (self.blend > 0))
        history = env.history.flatten(1)
        base = self.parent.actor(history)[0].tanh()
        proposal = self.actor.actor(history)[0].tanh()
        early = preparation_scale(physical,live,self.early_start_ms)
        return physical, live, history, base, proposal, scale, early


def full_capture(factory, ref, config, parent, actor, seed, *, visit_bands=False, late_bands=False, early_start_ms=None):
    torch.manual_seed(seed)
    env = GroundedRise(factory, 36, seed, ref)
    snapshots = {}
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        arm(env, seed)
        loop = ClosedLoop(env, parent, actor, early_start_ms=early_start_ms)
        bands = ((.037,.052),(.052,.078),(.078,.104)) if visit_bands else ((.037,.104),)
        if late_bands:
            bands = ((.078,.105),(.105,.126),(.126,.160))
        chosen = torch.zeros((len(bands),env.n), device=env.ids.device, dtype=torch.bool)
        for _ in range(155):
            gate_before = dict(blend=loop.blend.clone(),streak=loop.streak.clone(),
                               confirmation=loop.handoff.confirmation.clone(),latched=loop.handoff.latched.clone())
            physical, live, _, base, proposal, scale, early = loop.read(env)
            h = physical[:, 3]*.10
            okay = (dual_support(physical) & live & (loop.blend>=3) &
                    (physical[:, 8:10].abs().amax(-1)<.44) & (physical[:, 13:15].abs().amax(-1)<.45))
            for band, (lo,hi) in enumerate(bands):
                ids = (okay & ~chosen[band] & (h>=lo) & (h<hi)).nonzero(as_tuple=True)[0]
                if not len(ids):
                    continue
                chosen[band,ids] = True
                packed = env.capture(ids)
                progress = {name: getattr(env, name)[ids] for name in SNAPSHOT_FIELDS}
                for j, lane in enumerate(ids.tolist()):
                    event = dict(seed=seed, case=lane, seat=int(env.seat[lane])+1, start_ms=int(env.elapsed[lane])*10,
                                 height_mm=float(h[lane])*1000, pitch_rate=float(physical[lane,14])*10,
                                 vertical_speed_mps=float(physical[lane,12]), band=band)
                    snapshots[lane,band] = dict(event=event, state={k: v[j] for k,v in packed.items()},
                                                progress={k: v[j] for k,v in progress.items()},
                                                blend=loop.blend[lane].clone(), streak=loop.streak[lane].clone(),
                                                gate_before={k:v[lane].clone() for k,v in gate_before.items()})
            env.step(transition_command(proposal,base,physical,loop.blend,scale,early), 1500)
            if not bool(live.any()):
                break
    finally:
        env.e.close()
    return list(snapshots.values())


def branch(factory, ref, config, parent, actor, poses, starts, checkpoints=(), *, compare_authority=False,
           late_capture=False, early_start_ms=None):
    if compare_authority:
        feedback_profiles = (PROFILES[3], PROFILES[5], PROFILES[7])
        profiles = PROFILES[:2]+feedback_profiles*3
    elif late_capture:
        profiles = LATE_PROFILES
    else:
        profiles = PROFILES
    profile_count = len(profiles)
    width = profile_count+len(checkpoints)
    env = GroundedRise(factory, len(starts)*width, 516097, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        bank = {key: torch.stack([row["state"][key] for row in starts]) for key in starts[0]["state"]}
        picks = env.ids//width
        env.restore(env.ids, bank, picks)
        for name in starts[0]["progress"]:
            value = torch.stack([row["progress"][name] for row in starts])
            getattr(env,name).copy_(value[picks])
        env.seat[:] = env.ids.new_tensor([row["event"]["seat"]-1 for row in starts])[picks]
        env.init_geometry()
        if "gate_before" in starts[0]:
            before = {k:torch.stack([row["gate_before"][k] for row in starts])[picks] for k in starts[0]["gate_before"]}
            loop = ClosedLoop(env,parent,actor,before["streak"],before["blend"],early_start_ms=early_start_ms)
            loop.handoff.confirmation.copy_(before["confirmation"])
            loop.handoff.latched.copy_(before["latched"])
        else:
            blend = torch.stack([row["blend"] for row in starts])[picks]-1
            streak = torch.stack([row["streak"] for row in starts])[picks]-1
            loop = ClosedLoop(env,parent,actor,streak,blend,early_start_ms=early_start_ms)
        profile_ids = env.ids%width
        enabled = (profile_ids>=2) & (profile_ids<profile_count-int(late_capture))
        recipes = [recipe for _, recipe in profiles]+[profiles[0][1]]*len(checkpoints)
        teacher = CaptureBalance(env, *poses, recipes*len(starts), enabled)
        teacher.arm_lanes(enabled, balance_state(env), env.e._clearance())
        positions, actions, evidence, ready_frames = [], [], [], []
        off_once = torch.zeros_like(enabled)
        deadlines = env.elapsed.clone()+REPLAY_STEPS
        for tick in range(REPLAY_STEPS):
            physical, live, history, base, proposal, scale, early = loop.read(env)
            request = teacher.step(proposal, torch.full_like(env.elapsed, tick))
            for index, policy in enumerate(checkpoints, start=profile_count):
                lanes = slice(index, None, width)
                request[lanes] = policy.actor(history[lanes])[0].tanh()
            command = transition_command(request,base,physical,loop.blend,scale,early)
            if compare_authority:
                n = len(feedback_profiles)
                no_fade = (profile_ids>=2+n) & (profile_ids<2+2*n)
                direct = (profile_ids>=2+2*n) & enabled
                command[no_fade] = (base+projection(request,base,physical))[no_fade].clamp(-1.,1.)
                command[direct] = request[direct]
            if late_capture:
                direct = (profile_ids>=6) & (profile_ids<8)
                handoff = profile_ids==8
                command[direct] = request[direct]
                command[handoff] = base[handoff]
            positions.append(history.clone())
            actions.append((base+projection(request,base,physical,early)).clamp(-1.,1.))
            fraction = torch.maximum(loop.blend[:,None]/BLEND_TICKS,early)*scale
            ready_frames.append(live & ~off_once & (fraction[:,0]>.10))
            _, ended, _ = env.step(command, deadlines)
            s = model_state(env)
            off_once |= ((s[:, :2] < .06) & (s[:, 4:6] > .08)).any(-1)
            physical_high = dual_support(s) & ~off_once & ~ended & live & (s[:,3]>=.80)
            quiet = (physical_high & ((s[:,3]*.10-float(env.e.height)).abs()<=.025) &
                     (s[:,8:10].abs().amax(-1)<=.13962634) & (s[:,13:15].abs().amax(-1)<=.05))
            evidence.append(torch.stack((physical_high,quiet),dim=-1))
            if tick%20==19 and bool(env.done.all()):
                break
        evidence = torch.stack(evidence, dim=1)
        streaks = torch.zeros_like(evidence[:,0],dtype=torch.long)
        longest = streaks.clone()
        for current in evidence.unbind(1):
            streaks = (streaks+1)*current
            longest = torch.maximum(longest,streaks)
        score = ((longest-1).clamp_min(0)*10).reshape(len(starts),width,2).cpu().tolist()
        hist = torch.stack(positions,1).cpu()
        action = torch.stack(actions,1).cpu()
        valid = torch.stack(ready_frames,1).cpu()
        return score,hist,action,valid
    finally:
        env.e.close()


def review_learned_recovery(args, factory, ref, config, parent, actor, poses, physical):
    previous = json.loads(args.review_report.read_text(encoding="utf-8"))
    if previous["physics"] != physical:
        raise ValueError("Matched review requires the same calibrated plant")
    saved = args.review_report.with_name("paired_starts.pt")
    if not saved.is_file():
        raise FileNotFoundError("Matched review requires the archived simulator states")
    snapshots = torch.load(saved,weights_only=True,map_location="cuda")
    if snapshots["physics"] != physical:
        raise ValueError("Matched simulator states use a different calibrated plant")
    keys = ("seed", "case", "start_ms")
    starts_by_event = {tuple(row["event"][key] for key in keys):row for row in snapshots["starts"]}
    cases = []
    for row in previous["results"]:
        if row["winner"] is None:
            continue
        start = starts_by_event[tuple(row["event"][key] for key in keys)]
        cases.append((row, start))
    if not cases:
        raise ValueError("No qualified correction cases to reproduce")
    policies = [checkpoint_loader(path, config).eval() for path in args.review_model]
    late_capture = previous.get("late_capture",False)
    profiles = LATE_PROFILES if late_capture else PROFILES
    result, _, _, _ = branch(factory,ref,config,parent,actor,poses,[row[1] for row in cases],policies,
                              late_capture=late_capture,early_start_ms=previous.get("early_start_ms"))
    profile_names = [name for name,_ in profiles]
    rows = []
    for (previous_row, state), scores in zip(cases, result, strict=True):
        learner = tuple(dict(high_ms=high, stand_ms=stand) for high, stand in scores[:2])
        high, stand = scores[profile_names.index(previous_row["winner"])]
        current = {path.stem:dict(high_ms=h,stand_ms=q)
                   for path, (h,q) in zip(args.review_model,scores[len(profiles):], strict=True)}
        rows.append(dict(event=state["event"], learner=learner,
                         repeated_teacher=dict(profile=previous_row["winner"], high_ms=high, stand_ms=stand),
                         checkpoints=current))
    save_json(args.out/"matched_recovery.json", dict(physics=physical, rows=rows))
    print(json.dumps(rows), flush=True)


def balanced_starts(fresh, visit_bands):
    kept = []
    for seat in (1,2,3):
        candidates = [row for row in fresh if row["event"]["seat"]==seat]
        if not visit_bands:
            kept.extend(sorted(candidates,key=lambda row: (abs(row["event"]["pitch_rate"]),
                                                            abs(row["event"]["height_mm"]-62.)))[:8])
            continue
        for band in (0,1,2):
            rows = [row for row in candidates if row["event"]["band"]==band]
            used_seeds = set()
            for target_rate in (-3., -1., 0., 2.):
                if not rows:
                    break
                winner = min(range(len(rows)), key=lambda i: (rows[i]["event"]["seed"] in used_seeds,
                             abs(rows[i]["event"]["pitch_rate"]-target_rate)))
                selected = rows.pop(winner)
                used_seeds.add(selected["event"]["seed"])
                kept.append(selected)
    return kept


def compare_teacher_authority(args, factory, ref, config, parent, actor, poses, physical):
    report = json.loads(args.authority_bank.read_text(encoding="utf-8"))
    archive = torch.load(args.authority_bank.with_name("paired_starts.pt"),weights_only=True,map_location="cuda")
    if report["physics"]!=physical or archive["physics"]!=physical:
        raise ValueError("Authority comparison requires the same calibrated plant")
    keys = ("seed", "case", "start_ms")
    prior = {tuple(row["event"][key] for key in keys):row for row in report["results"]}
    cases = []
    for seat in (1,2,3):
        pool = [row for row in archive["starts"] if row["event"]["seat"]==seat]
        for band in (0,1,2):
            states = [row for row in pool if row["event"]["band"]==band]
            states.sort(key=lambda row: prior[tuple(row["event"][key] for key in keys)]["baseline_high_ms"],reverse=True)
            cases.extend(states[:2])
    modes = ("learner", "learner_repeat", *(f"{mode}_{profile}" for mode in ("existing", "full_projected", "direct")
                                                for profile in ("slow_strong", "medium_smooth", "firm_deep")))
    results = []
    for i in range(0,len(cases),8):
        trial = cases[i:i+8]
        scores,_,_,_ = branch(factory,ref,config,parent,actor,poses,trial,compare_authority=True)
        for start,outcomes in zip(trial,scores,strict=True):
            results.append(dict(event=start["event"], branches={label:dict(high_ms=h,stand_ms=q)
                                 for label,(h,q) in zip(modes,outcomes,strict=True)}))
        save_json(args.out/"authority_review.json", dict(physics=physical,tested=len(results),complete=len(results)==len(cases),
                                                        results=results))
        print("authority review", len(results), "of", len(cases), flush=True)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "residual", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--review-report", type=Path)
    cli.add_argument("--review-model", action="append", type=Path, default=[])
    cli.add_argument("--authority-bank", type=Path)
    cli.add_argument("--seed", action="append", type=int)
    cli.add_argument("--visit-bands", action="store_true")
    cli.add_argument("--late-bands", action="store_true")
    cli.add_argument("--source-early-start-ms", type=int)
    args = cli.parse_args()
    if args.review_report and not args.review_model:
        cli.error("Use --review-report together with one or more --review-model")
    plant = args.root/"motor_envelope_1208/candidate_frozen"
    config = torch.load(args.checkpoint,map_location="cuda",weights_only=True)
    physical = digest(plant/"wheel_plant.json")
    if config["physics"] != physical:
        raise ValueError("The feedback teacher needs the calibrated plant")
    args.out.mkdir(parents=True,exist_ok=False)
    factory, ref = setup(plant,args.out), ref_data(args.root/"calibration","held")
    parent, actor = load_grounded_policy(config).eval(), checkpoint_loader(args.residual,config).eval()
    poses = load_balance(args.root,plant)
    if args.authority_bank:
        compare_teacher_authority(args, factory, ref, config, parent, actor, poses, physical)
        return
    if args.review_report:
        review_learned_recovery(args, factory, ref, config, parent, actor, poses, physical)
        return
    challengers = [checkpoint_loader(path,config).eval() for path in args.review_model]
    profiles = LATE_PROFILES if args.late_bands else PROFILES
    fresh = []
    for seed in (args.seed or SEEDS):
        captured = full_capture(factory,ref,config,parent,actor,seed,visit_bands=args.visit_bands,
                                late_bands=args.late_bands,early_start_ms=args.source_early_start_ms)
        fresh.extend(captured)
        print("learner states",seed,len(captured),flush=True)
    chosen = balanced_starts(fresh,args.visit_bands or args.late_bands)
    torch.save(dict(physics=physical, starts=[dict(row, state={k:v.cpu() for k,v in row["state"].items()},
               progress={k:v.cpu() for k,v in row["progress"].items()},blend=row["blend"].cpu(),streak=row["streak"].cpu())
               | dict(gate_before={k:v.cpu() for k,v in row["gate_before"].items()})
               for row in chosen]),args.out/"paired_starts.pt")
    results, samples = [], []
    for i in range(0,len(chosen),8):
        trial = chosen[i:i+8]
        score,hist,commands,masks = branch(factory,ref,config,parent,actor,poses,trial,challengers,
                                           late_capture=args.late_bands,early_start_ms=args.source_early_start_ms)
        for j,(start,scores) in enumerate(zip(trial,score,strict=True)):
            reference = max(x[0] for x in scores[:2])
            stable_reference = max(x[1] for x in scores[:2])
            feedback, policies = scores[:len(profiles)],scores[len(profiles):]
            applied_profiles = 6 if args.late_bands else len(profiles)
            valid = [k for k,(high,quiet) in enumerate(feedback) if 2<=k<applied_profiles and
                     (high>=max(150,reference+60) or (quiet>=max(220,stable_reference+120) and high>=reference))]
            winner = max(valid,key=lambda k:(scores[k][1],scores[k][0])) if valid else None
            results.append(dict(event=start["event"], baseline_high_ms=reference, baseline_stand_ms=stable_reference,
                                winner=profiles[winner][0] if winner is not None else None,
                                branches={name:dict(high_ms=h,stand_ms=q) for (name,_),(h,q) in zip(profiles,feedback,strict=True)},
                                checkpoints={p.stem:dict(high_ms=h,stand_ms=q) for p,(h,q) in zip(args.review_model,policies,strict=True)}))
            if winner is None:
                continue
            k = j*len(scores)+winner
            h,u = hist[k][masks[k]],commands[k][masks[k]]
            if not len(h):
                continue
            m = start["event"]
            samples.append(dict(seed=m["seed"],case=m["case"],handoff_ms=m["start_ms"],history=h,actions=u,
                                metrics=dict(first_low_ms=m["start_ms"],first_high_ms=None,
                                             high_ms=scores[winner][0],stand_ms=scores[winner][1],low_ms=0)))
        print("learner intervention replay", i+len(trial), "of",len(chosen),"qualified",len(samples),flush=True)
    save_json(args.out/"learner_teacher_audit.json",dict(physics=physical,source=str(args.residual),captured=len(fresh),
              tested=len(chosen),useful=len(samples),seats=dict(Counter(r["event"]["seat"] for r in results if r["winner"])),
              late_capture=args.late_bands,early_start_ms=args.source_early_start_ms,results=results))
    torch.save(dict(physics=physical,labels=samples),args.out/"demonstrations.pt")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
