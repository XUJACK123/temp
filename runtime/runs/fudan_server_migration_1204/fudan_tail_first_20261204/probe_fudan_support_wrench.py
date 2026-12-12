"""Trace floor support and joint authority during uninterrupted seated load transfer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v11 import height_points, load_policy, save_json, setup, status
from verify_fudan_wrench_replay import replay


class WrenchTrace:
    def __init__(self):
        self.samples = []

    def __call__(self, env):
        e, c, p = env.e, env.e.contacts, env.e.wheel_plant
        ctl = e.coordination_target_controller
        w = c.worlds.long().clamp(0, env.n - 1)
        a, b = c.geoms.unbind(1)
        first = a == c.floor
        g = torch.where(first, b, a).long().clamp(0, e.mj.ngeom - 1)
        address = c.address.long()
        valid = (c.slots < c.total[0]) & (address >= 0) & (first | (b == c.floor))
        raw = c.force[w, address.clamp(0, c.force.shape[1] - 1)].clamp_min(0.)
        z = torch.where(valid, raw * c.frames[:, 0, 2] * torch.where(first, 1., -1.), 0.)
        z = z.clamp_min(0.) / e.weight
        com = wp.to_torch(e.data.subtree_com)[:, p.base, :2]
        forward = p.xmat[:, p.base, :2, 0]
        forward = forward / forward.norm(dim=1, keepdim=True).clamp_min(1.e-6)
        point = wp.to_torch(e.data.contact.pos)[:, :2]
        x = ((point - com[w]) * forward[w]).sum(1)
        by_geom = e.qpos.new_zeros((env.n, e.mj.ngeom, 2))
        by_geom.flatten(0, 1).index_add_(0, w * e.mj.ngeom + g,
                                        torch.column_stack((z, torch.where(valid, 1000. * z * x, 0.))))
        wheel, belly, other = e._contact_values()
        hip = e.qpos[:, [7, 10]]
        margin = torch.minimum(hip - env.hip_range[0], env.hip_range[1] - hip)
        q = e._reported_positions(e.qpos[:, 7:])
        self.samples.append({k: v.detach().cpu().clone() for k, v in dict(
            time_ms=env.elapsed * 10, alive=(e.phase > 0) & ~env.done, wheel=wheel,
            body_force=env.belly_force(), body_contact=belly, other_contact=other,
            clearance_mm=1000. * e._clearance(), ends_mm=1000. * (height_points(e) - env.sequence.origin),
            hip_margin_deg=torch.rad2deg(margin), target=ctl.target, position=q, velocity=e.qvel[:, 6:],
            commanded_nm=ctl.requested, applied_nm=ctl.motor, torque_budget=e.cap.expand_as(ctl.motor),
            joint_nm=ctl.virtual_effort, pitch_rate=e.qvel[:, 4], geom_support=by_geom).items()})
        if len(self.samples) == 1:
            self.meta = [dict(id=i, name=e.mj.geom(i).name, body=e.mj.body(int(e.mj.geom_bodyid[i])).name,
                              x_mm=1000. * float(e.mj.geom_pos[i, 0]), base=int(e.mj.geom_bodyid[i]) == p.base)
                         for i in range(e.mj.ngeom)]

    def output(self, file, rows):
        a = {k: torch.stack([s[k] for s in self.samples]).numpy() for k in self.samples[0]}
        np.savez_compressed(file, **a)
        support = np.minimum(a["wheel"].sum(2), 1. - a["body_force"])
        good = a["alive"] & ~a["other_contact"] & (a["wheel"].min(2) >= .12)
        cases=[]
        for i, result in enumerate(rows):
            if not result["transfer"]:
                continue
            valid = np.flatnonzero(good[:,i] & (support[:,i] >= .50))
            if not len(valid):
                continue
            chunks=np.split(valid,np.flatnonzero(np.diff(valid)>1)+1)
            held = max(chunks,key=lambda chunk:(len(chunk), float(support[chunk,i].mean())))
            j=int(held[np.argmax(support[held,i])])
            pressure = a["geom_support"][j,i,:,0]
            bases = [g["id"] for g in self.meta if g["base"]]
            contact = max(bases,key=lambda k:pressure[k])
            wx=float(a["geom_support"][j,i,contact,1]/max(1.e-6,pressure[contact]))
            applied=np.abs(a["applied_nm"][held,i])/a["torque_budget"][held,i]
            headroom=np.rad2deg(a["target"][j,i]-a["position"][j,i])
            cases.append(dict(seat=result["seat"], row=i, stopped=result["stop_reason"],
                first_ms=int(a["time_ms"][held[0],i]), last_ms=int(a["time_ms"][held[-1],i]),
                peak_ms=int(a["time_ms"][j,i]), peak_share=float(support[j,i]),
                remaining_belly=float(a["body_force"][j,i]), belly_geom=self.meta[contact],
                belly_geom_share=float(pressure[contact]), belly_contact_from_com_mm=wx,
                hip_margin_deg=a["hip_margin_deg"][j,i].tolist(), target_minus_position_deg=headroom.tolist(),
                wheel_from_com_mm=[float(a["geom_support"][j,i,g["id"],1]/max(1.e-6,pressure[g["id"]]))
                                   for g in self.meta if "wheel" in g["body"].lower() and pressure[g["id"]]>.05],
                applied_nm=a["applied_nm"][j,i].tolist(), joint_nm=a["joint_nm"][j,i].tolist(),
                cap_fraction=(applied>=.96).mean(0).tolist(), clearance_mm=float(a["clearance_mm"][j,i])))
        return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","reference","paths","recipes","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    paths, plans=(json.loads(p.read_text()) for p in (args.paths,args.recipes))
    torch.set_num_threads(1)
    batches=[]
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        ref=load_policy(args.reference)
        for i,seed in enumerate((657391,657397)):
            status(args.out,"tracing_floor_support",seed=seed)
            initial=spawn(factory,seed,36)
            trace=WrenchTrace()
            rows,_,_=replay(factory,ref,initial,paths,plans[i],seed,brake=2.5,observer=trace)
            batches.append(dict(seed=seed,cases=trace.output(args.out/f"trace_{seed}.npz",rows)))
            save_json(args.out/"paired.json",batches)
    status(args.out,"floor_support_traced")


if __name__ == "__main__":
    main()
