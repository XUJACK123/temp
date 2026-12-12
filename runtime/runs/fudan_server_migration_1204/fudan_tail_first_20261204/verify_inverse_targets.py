import json
from pathlib import Path
import torch
import coordination_target_control as pd
from train_fudan_tail_first_v5 import CONFIG, TailEnv, setup, save_json

def main():
    torch.set_num_threads(1)
    root = Path.cwd()
    stage = root / "inverse_support"
    raw = json.loads((stage / "inverse_support.json").read_text())
    picks = [next(p for p in seat if p["belly_fraction"]==.5) for seat in raw]
    with torch.cuda.stream(torch.cuda.Stream()):
        factory = setup(Path(__import__("sys").argv[1]), stage / "target_limits")
        env = TailEnv(factory, 3, 655671, CONFIG["ordered"], False)
        e = env.e
        c = e.coordination_target_controller
        q = e._reported_positions(e.tensor([p["qpos"][7:] for p in picks]))
        speed = torch.zeros_like(q)
        spring, _ = e.plant.spring(q, speed)
        linkage = e.plant.linkage(q)
        need = e.tensor([p["motor_nm"] for p in picks])
        args = (q, speed, c.reference, linkage, e.plant.sign, spring, c.scale)
        targets = pd.requests_to_targets(need, *args)
        clipped = targets.clamp(c.minimum, c.maximum)
        attainable = pd.targets_to_requests(clipped, *args).clamp(-e.cap, e.cap)
        rows = []
        for i in range(len(picks)):
            rows.append(dict(seat=i+1, motor_need_nm=need[i].tolist(),
                             motor_from_clipped_target_nm=attainable[i].tolist(),
                             target_angle_error_deg=((targets[i]-clipped[i])*c.scale).rad2deg().tolist(),
                             motor_shortfall_nm=(need[i]-attainable[i]).tolist()))
        save_json(stage / "target_limits.json", rows)
        e.close()

if __name__ == "__main__":
    main()
