"""Compare reachable rise references on complete seated trajectories with frozen actors."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import run_local_torque as runner


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--center", type=Path, required=True)
    p.add_argument("--candidates", type=int, required=True)
    p.add_argument("--spread", type=float, default=.65)
    p.add_argument("--search-seed", type=int, required=True)
    p.add_argument("--pool", type=Path, nargs="+")
    p.add_argument("--pulse-spread",type=float,default=0.)
    args, rest = p.parse_known_args()
    out = Path(rest[rest.index("--out")+1])
    center = json.loads(args.center.read_bytes())
    u = np.asarray(center["u"])
    rng = np.random.default_rng(args.search_seed)
    variations = rng.normal(size=(args.candidates, len(u))) * args.spread
    for i, row in enumerate(variations):
        if i % 4 == 0:
            row[16:] = 0
        elif i % 4 == 1:
            row[:12] = 0
        elif i % 4 == 2:
            row[24:] = 0
    choices = np.clip(u + variations, -1., 1.)
    choices[0] = u
    pulse = np.asarray(center.get("pulse_delta", [0.]*16))
    pulses = np.clip(pulse + rng.normal(size=(args.candidates,16))*args.pulse_spread,-1.5,1.5)
    pulses[0] = pulse
    if args.pool:
        choices = np.array([json.loads(path.read_bytes())["u"] for path in args.pool])
        pulses = np.array([json.loads(path.read_bytes()).get("pulse_delta",[0.]*16) for path in args.pool])
        if len(choices) != args.candidates:
            p.error("pool size differs from candidate count")
    base_loader = runner.load_controller

    def load(mode):
        folder = base_loader(mode)
        task = sys.modules["seated_torque_task"].SeatedTorqueTask
        original = task.__init__
        def initialize(self, *a, **kwargs):
            original(self, *a, **kwargs)
            if self.teacher is None or self.num_envs % len(choices):
                raise ValueError("Expected anchored task and equal replication per candidate")
            u_batch = self.env.tensor(choices).repeat(self.num_envs//len(choices), 1)
            self.teacher.u = u_batch
            self.teacher.pulse_delta = self.env.tensor(pulses).repeat(self.num_envs//len(choices), 1)
            self.teacher.pre = self.teacher._settings(u_batch)
        task.__init__ = initialize
        return folder
    runner.load_controller = load
    sys.argv = [sys.argv[0], *rest, "--record-cases", "--exhaust-evaluation"]
    runner.main()
    cases = json.loads((out/"cases.json").read_bytes())["cases"]
    scores = []
    for i, row in enumerate(choices):
        take = slice(i,None,len(choices))
        ms = 10*np.asarray(cases["supported_ticks"][take])
        scores.append(dict(idx=i, trials=len(ms), held50=int((ms>=50).sum()), held300=int((ms>=300).sum()),
                           held1000=int((ms>=1000).sum()), mean_ms=float(ms.mean()), max_ms=int(ms.max()),
                           handed=int(sum(cases["handed_off"][take])), passed=int(sum(cases["passed"][take])),
                           finished=int(sum(cases["finished"][take]))))
    scores.sort(key=lambda x:(x["passed"],x["handed"],x["held1000"],x["held300"],x["held50"],x["mean_ms"]), reverse=True)
    for rank, item in enumerate(scores[:6]):
        ref = dict(center, u=choices[item["idx"]].tolist(),pulse_delta=pulses[item["idx"]].tolist())
        (out/f"reference_{rank}.json").write_text(json.dumps(ref,indent=2)+"\n")
    (out/"candidates.json").write_text(json.dumps({"choices":choices.tolist(),"pulse_delta":pulses.tolist(),"scores":scores},indent=2)+"\n")
    print("TOP", scores[:5], flush=True)


if __name__ == "__main__":
    main()
