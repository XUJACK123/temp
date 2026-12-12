"""Natural complete resets and position-bounded standing evaluation."""
import json
import time
import numpy as np
import torch
from analyze_support_round import episode


def metrics(s, xy):
    t,on,guard,h,belly,other,gr,gl,fr,fl,roll,pitch,wr,wp,upright=s.T
    lost=np.maximum.accumulate((on>0)&(((gr>8)&(fr<.06))|((gl>8)&(fl<.06))))
    valid=(on>0)&(guard==0)&(belly==0)&(other==0)&~lost
    valid &= (gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)&(h>=80)&(upright>0)
    valid &= (np.maximum(abs(roll),abs(pitch))<=np.deg2rad(8))&(np.maximum(abs(wr),abs(wp))<=.5)
    edges=np.flatnonzero(np.diff(np.r_[False,valid,False]))
    segments=list(zip(edges[::2],edges[1::2]))
    best=0
    peak=0.
    for start,end in segments:
        excursion=np.linalg.norm(xy[start:end]-xy[start],axis=1)
        peak=max(peak,float(excursion.max()))
        far=np.flatnonzero(excursion>.30)
        stop=start+int(far[0])-1 if len(far) else end-1
        best=max(best,int(t[stop]-t[start]))
    guard_hits=np.flatnonzero(guard)
    end=int(guard_hits[0]) if len(guard_hits) else len(s)-1
    enabled=on>0
    supported=enabled&(guard==0)&(belly==0)&(other==0)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)&(gr<=8)&(gl<=8)
    reached=lambda mask: bool(np.any(mask))
    if segments:
        stage="held_10s" if best>=10000 else "standing_hold"
    elif reached(supported&(h>=80)):
        stage="high_to_stand"
    elif reached(supported&(h>=35)):
        stage="loaded_ascent"
    else:
        stage="initial_support"
    displacement=None
    if segments:
        start=segments[0][0]
        displacement=float(np.linalg.norm(xy[start:end+1]-xy[start],axis=1).max())
    return dict(first_ms=int(t[segments[0][0]]) if segments else None,
                strict_ms=episode(s,np.zeros(len(s)))["strict_stand_ms"],bounded_ms=best,
                peak_loaded_mm=float(h[supported].max()) if supported.any() else None,
                recovered=len(segments)>1,standing_intervals_ms=[[int(t[a]),int(t[b-1])] for a,b in segments],
                max_excursion_m=peak,guard=int(guard[guard_hits[0]]) if len(guard_hits) else 0,
                stage=stage,after_entry_max_m=displacement,first_guard_ms=int(t[end]) if len(guard_hits) else None,
                terminal_body_contact=bool(belly[end] or other[end]),terminal_tilt_rad=float(max(abs(roll[end]),abs(pitch[end]))),
                last_height_mm=float(h[end]),last_upright=bool(upright[end]),last_belly_contact=bool(belly[end]))


@torch.inference_mode()
def evaluate_parent(out, actor, factory, ref, config, teacher, env_type, arm, seed, *, runs=range(13),
                    development_seed=540113, diagnostic_route=None, diagnostic_seats=(2,),
                    known_lanes=(7,24), prepare_control=None, record_replay=False):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for run in runs:
        dev=run==0
        world_seed=development_seed if dev else seed
        folder=out/("development" if dev else f"known_{run:02d}")
        path=folder/"rows.json"
        if path.exists():
            if record_replay and not (folder/"replay.npz").exists():
                raise ValueError(f"Cached evaluation has no physical replay: {folder}")
            rows.extend(json.loads(path.read_text()))
            continue
        if folder.exists():
            folder.rename(folder.with_name(f"{folder.name}_incomplete_{time.time_ns()}"))
        torch.manual_seed(world_seed)
        env=env_type(factory,36,world_seed,ref)
        try:
            teacher.configure(env,config)
            arm(env,world_seed)
            actor.reset_episode()
            control = prepare_control(env) if prepare_control is not None else None
            if diagnostic_route is not None:
                # Diagnostic use only. Final evaluation always routes from the board frame.
                actor.route=torch.cdist(actor.pose(env.history.flatten(1)),actor.prototypes).argmin(1)
                actor.route[torch.isin(env.seat,env.seat.new_tensor(diagnostic_seats))]=diagnostic_route
            trace=teacher.SupportTrace(folder)
            trace.begin(env)
            lanes=list(range(env.n)) if dev else list(known_lanes)
            initial=env.e.qpos.cpu().numpy().copy()
            points=[]
            replay=[]
            activation=torch.full_like(env.elapsed,-1)
            for tick in range(1501):
                trace.sample(env,(env.e.phase>0)&~env.done)
                points.append(env.e.qpos[:,:2].clone())
                if record_replay:
                    replay.append(env.e.qpos.clone())
                if tick==1500 or bool(env.done[lanes].all()):
                    break
                history=env.history.flatten(1)
                action=actor.actor(history)[0].tanh()
                if control is not None:
                    action=control(history,action,tick,(env.e.phase>0)&~env.done)
                balance_age=getattr(getattr(actor,"standing_correction",None),"age",None)
                if balance_age is not None:
                    opens=(balance_age>10)&(activation<0)&~env.done&(actor.route==0)
                    activation=torch.where(opens,env.elapsed*10,activation)
                env.step(action,1501)
            trace.finish(world_seed)
            xy=torch.stack(points,dim=1).cpu().numpy()
            np.savez_compressed(folder/"position.npz",xy=xy,initial_qpos=initial)
            if record_replay:
                np.savez_compressed(folder/"replay.npz",qpos=torch.stack(replay,dim=1).cpu().numpy())
            with np.load(folder/f"seed_{world_seed}.npz") as f:
                batch=[dict(seed=world_seed,reset=run,lane=i,seat=int(f["seats"][i]),route=int(actor.route[i]),
                            **metrics(f["samples"][i],xy[i])) for i in lanes]
                if hasattr(getattr(actor,"standing_correction",None),"age"):
                    for row in batch:
                        value=int(activation[row["lane"]])
                        row["balance_enabled_ms"]=value if value>=0 else None
                head=getattr(actor.second,"fold_correction",None)
                decision=getattr(head,"apply_on_episode",None)
                if decision is not None:
                    for row in batch:
                        i=row["lane"]
                        active=(row["route"]==1 and tick>40 and bool(f["samples"][i,40,1])
                                and not bool(f["samples"][i,40,2]))
                        row["fold_correction_enabled"]=active and bool(decision[i].item())
            tmp=path.with_suffix(".partial")
            tmp.write_text(json.dumps(batch,indent=2))
            tmp.replace(path)
            rows.extend(batch)
        finally:
            env.e.close()
    temporary=out/"baseline.partial"
    temporary.write_text(json.dumps(rows,indent=2))
    temporary.replace(out/"baseline.json")
