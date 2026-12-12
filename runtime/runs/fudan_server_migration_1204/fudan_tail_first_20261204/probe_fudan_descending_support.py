"""Follow the static wheel-only support branch down from a validated standing pose."""
import argparse
from pathlib import Path

import numpy as np
import torch

from probe_fudan_tail_attainable_pose import Geometry
from train_fudan_tail_first_v9 import CONFIG, TailEnv, save_json, setup, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rng = np.random.default_rng(656491)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory = setup(args.inputs, args.out)
        env = TailEnv(factory, 3, 656491, CONFIG["ordered"], False)
        geom = Geometry(env, enforce_target_limits=True)
        total = []
        for index, anchor in enumerate(factory[2]["support_pose"]):
            anchor = np.asarray(anchor)
            upright = geom.features(anchor)
            seed = upright
            trace = []
            for mm in (140, 120, 100, 80, 60, 45, 30, 20, 12, 8, 5, 3):
                status(args.out, "following_wheel_only_support", support_pose=index, target_mm=mm)
                spread = np.array([.08,.12,.12,.27,.12,.27])
                priors = [seed, upright, *(seed+rng.normal(size=6)*spread for _ in range(2))]
                attempts = [geom.search(anchor,0.,mm/1000.,guess,seed) for guess in priors]
                choice = min(attempts, key=lambda row:(not row["valid"],row["loss"]))
                if choice["valid"]:
                    seed = np.asarray(choice["points"])
                trace.append(dict(choice,target_mm=mm,standing_origin=index))
                save_json(args.out/f"branch_{index}.json",trace)
            total.append(trace)
        env.e.close()
        save_json(args.out/"standing_to_low.json",total)
    status(args.out,"descending_support_complete")


if __name__ == "__main__":
    main()
