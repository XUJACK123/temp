"""Capture matched Warp policy rollouts and render the recorded poses to MP4."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def capture(args):
    import mujoco
    import numpy as np
    import torch
    import train_fudan_tail_first_v11 as tail

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    seed, count = 657757, 18
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        models = [tail.load_policy(p) for p in (args.baseline, args.final)]
        factory = tail.setup(args.inputs, args.out)
        source = tail.TailEnv(factory, count, seed, tail.CONFIG["ordered"], False)
        tail.vary_seated_starts(source, seed, None)
        source.forward()
        start = source.capture(source.ids)
        wait = int(source.e.pre_enable_wait.max())
        source.e.close()
        env = tail.TailEnv(factory, count * len(models), seed, tail.CONFIG["ordered"], False)
        try:
            env.restore(env.ids, start, env.ids % count)
            rows = []
            for _ in range(wait + 310):
                obs = env.history
                actions = []
                for i, policy in enumerate(models):
                    frames = obs[i * count:(i + 1) * count]
                    actions.append(policy.targets(policy(frames[:, -1], frames.flatten(1))))
                env.step(torch.cat(actions), tail.HORIZON)
                wheels, belly_contact, _ = env.e._contact_values()
                rear = (tail.height_points(env.e) - env.sequence.origin)[:, 0] * 1000.
                rear = torch.where(env.elapsed > 0, rear, 0.)
                rows.append(torch.column_stack((env.e.qpos, env.elapsed * 10,
                                                1000. * env.e._clearance(), 100. * wheels,
                                                100. * env.belly_force(), rear, belly_contact,
                                                env.e.phase > 0, env.reason)))
            event_times = env.sequence.times.cpu().numpy().reshape(2, count, -1)
            share = env.sequence.share_best.cpu().numpy().reshape(2, count)
            seat = env.seat[:count].cpu().numpy()
            track = torch.stack(rows, 0).transpose(0, 1).cpu().numpy().reshape(2, count, len(rows), -1)
            visual_limit = (track[1, :, :, -2] > 0.) & (track[1, :, :, -3] > 0.)
            score = np.abs(share[1] - np.median(share[1]))
            score += np.where(visual_limit.any(1), 0., 1.)
            case = int(score.argmin())
            nq = env.e.mj.nq
            mujoco.mj_saveModel(env.e.mj, str(args.out / "frozen_visual.mjb"), None)
        finally:
            env.e.close()
    lanes = []
    for i, lane in enumerate(track[:, case]):
        visible = (lane[:, -2] > 0.) & (lane[:, nq] <= 3000.)
        if not visible.any():
            raise RuntimeError(f"No enabled video frames for lane {i}")
        lanes.append(lane[visible])
    np.savez_compressed(args.out / "seated_trace.npz", before=lanes[0], after=lanes[1])
    summary = dict(seed=seed, case=case + 1, seat=int(seat[case]) + 1, n=count,
                   peak_share_percent=[100. * float(s) for s in share[:, case]],
                   max_clearance_mm=[float(lane[:, nq + 1].max()) for lane in lanes],
                   event_times_ms=event_times[:, case].tolist(),
                   weight_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.baseline, args.final)])
    (args.out / "seated_video.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def capture_direct(args):
    import mujoco
    import numpy as np
    import torch
    from benchmark_local_frozen_policies import load_actor
    from supermimic_dynamics import action_of
    from supermimic_seated_env import METRICS, SeatedEnv
    from supermimic_seated_eval import concatenate
    from train_fudan_recover import vary_seated_starts
    from train_local_support_duration import tail

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if (tail.digest(args.inputs / "wheel_plant.json"), tail.digest(args.inputs / "starts.json")) != (tail.PHYSICS, tail.STARTS):
        raise ValueError("Mismatched frozen physical inputs")
    seed, per_seed = args.seed, 72
    seeds = (seed,) if args.review_second_seed is None else (seed, args.review_second_seed)
    count = len(seeds) * per_seed
    geometry_clip = args.alignment_clip or args.frozen_review_clip
    if not args.single and args.baseline is None:
        raise ValueError("A comparison requires a baseline policy")
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        paths = (args.final,) if args.single else (args.baseline, args.final)
        policies = [load_actor(path, "direct") for path in paths]
        factory = tail.setup(args.inputs, args.out)
        snapshots, waits = [], []
        for scenario_seed in seeds:
            source = SeatedEnv(factory, per_seed, scenario_seed)
            try:
                vary_seated_starts(source, scenario_seed, None)
                source.forward()
                snapshots.append(source.snapshot(source.ids))
                waits.append(int(source.e.pre_enable_wait.max()))
            finally:
                source.e.close()
        start, wait = concatenate(snapshots), max(waits)
        env = SeatedEnv(factory, len(policies) * count, seed)
        if geometry_clip:
            env.e.v2_graphs = {}
        try:
            env.seed_from(start, env.ids % count)
            rows, separations = [], []
            for _ in range(wait + (130 if geometry_clip else 200)):
                obs = env.history.flatten(1)
                if args.frozen_review_clip:
                    obs = obs.half().float()
                command = torch.cat([action_of(policy, obs[i * count:(i + 1) * count])
                                     for i, (policy, _) in enumerate(policies)])
                env.step(command, 1500)
                s = env.final_state
                rear = torch.where(env.elapsed > 0, env.rear_height() - env.rear_origin, 0.)
                rows.append(torch.column_stack((env.e.qpos, env.elapsed * 10, s[:, 3] * 100,
                                                100 * s[:, :2], 100 * s[:, 2], 1000 * rear,
                                                s[:, 6], env.e.phase > 0, env.reason)))
                if args.single or geometry_clip:
                    plant = env.e.wheel_plant
                    centers = plant.geom_pos[:, plant.wheels]
                    forward = env.rotation(env.e.qpos[:, 3:7])[:, :, 0]
                    separations.append(((centers[:, 0] - centers[:, 1]) * forward).sum(1).abs() * 1000.)
            durations = (env.best_achievement - 1).clamp_min(0).mul(10).cpu().numpy().reshape(len(policies), count, -1)
            track = torch.stack(rows).cpu().numpy().transpose(1, 0, 2).reshape(len(policies), count, len(rows), -1)
            stops = env.first_stop.cpu().numpy().reshape(len(policies), count)
            separation = (torch.stack(separations).cpu().numpy().T.reshape(len(policies), count, -1)
                          if separations else None)
            seat = env.seat[:count].cpu().numpy()
            nq = env.e.mj.nq
            mujoco.mj_saveModel(env.e.mj, str(args.out / "frozen_visual.mjb"), None)
        finally:
            env.e.close()
    share, loaded = METRICS.index("transfer50"), METRICS.index("loaded3")
    eligible = (track[..., nq] > 0).any(axis=2).all(axis=0)
    if not eligible.any():
        raise RuntimeError("No matched enabled replay")
    if args.case is not None:
        case = args.case - 1
        if not 0 <= case < count or not eligible[case]:
            raise ValueError(f"Case {args.case} is outside the enabled paired replays")
        selection = "Use a specified case from the frozen evaluation."
    elif args.single:
        initial = (track[0, :, :, nq] >= 600.) & (track[0, :, :, nq] < 800.) & (track[0, :, :, -1] == 0.)
        usable = np.flatnonzero(eligible & (initial.sum(1) == 20))
        if len(usable):
            distance = np.where(initial, separation[0], 0.).sum(axis=1) / 20.
            case = min(usable, key=lambda i: abs(distance[i] - np.median(distance[usable])))
        else:
            case = int(np.flatnonzero(eligible)[0])
        selection = "Select a representative early wheel-center separation within the recorded batch."
    elif args.alignment_clip:
        phase_values = []
        usable = eligible.copy()
        for ms in (500, 790):
            present = (track[..., nq] == ms) & (track[..., -1] == 0.) & (track[..., -2] > 0.)
            usable &= present.any(2).all(0)
            selected = np.take_along_axis(separation, present.argmax(2)[..., None], axis=2)[..., 0]
            phase_values.append(selected)
        if not usable.any():
            raise RuntimeError("No case reached both 500 and 790 ms under both policies")
        early, late = [v[1] - v[0] for v in phase_values]
        trend = usable & (early < 0.) & (late > 0.)
        if trend.any():
            usable = trend
        errors = abs(early - np.median(early[usable])) + abs(late - np.median(late[usable]))
        case = int(np.flatnonzero(usable)[np.argmin(errors[usable])])
        selection = "A matched example near the median of the early narrowing and later reopening."
    else:
        case = max(np.flatnonzero(eligible), key=lambda i: (
            durations[0, i, loaded] >= 100 and durations[1, i, share] < 50,
            durations[0, i, loaded] >= 100 and durations[1, i, loaded] < 100,
            durations[0, i, share] >= 50 and durations[1, i, share] < 50,
            durations[0, i, loaded] - durations[1, i, loaded]))
        selection = "Choose a matched case where the baseline sustained load longer."
    tracks, metrics, wheel_distances = [], [], []
    for i, lane in enumerate(track[:, case]):
        first = int(np.flatnonzero(lane[:, nq] > 0)[0])
        stop_tick = np.flatnonzero(lane[:, -1] != 0)
        end = min(first + (128 if geometry_clip else 190), len(lane))
        if stop_tick.size:
            end = min(end, int(stop_tick[0]) + 21)
        begin = max(0, first - 24)
        clip = lane[begin:end].copy()
        tracks.append(clip)
        if separation is not None:
            wheel_distances.append(separation[i, case, begin:end].copy())
        metrics.append(dict(continuous_ms=dict(zip(METRICS, durations[i, case].tolist(), strict=True)),
                            stop_ms=int(stops[i, case]), stop_flags=int(lane[-1, -1]),
                            max_clearance_mm=float(lane[:, nq + 1].max())))
    if args.single:
        np.savez_compressed(args.out / "seated_trace.npz", after=tracks[0], distance_mm=wheel_distances[0])
    else:
        extra = {}
        if geometry_clip:
            length = max(map(len, wheel_distances))
            extra["distance_mm"] = np.stack([np.pad(d, (0, length - len(d)), mode="edge") for d in wheel_distances])
        np.savez_compressed(args.out / "seated_trace.npz", before=tracks[0], after=tracks[1], **extra)
    summary = dict(seed=seed, case=int(case) + 1, seat=int(seat[case]) + 1, n=count, physics=tail.PHYSICS,
                   lane_titles=[f"SuperMimic · 第 {meta['update']} 次" for _, meta in policies],
                   subtitle="同一初态 · 坐姿 {seat} · 0.3 倍速 · 蓝色右轮，橙色左轮 · 线框为车架",
                   selection=selection,
                   single=args.single, weight_sha256=[tail.digest(p) for p in paths], metrics=metrics)
    if args.alignment_clip:
        summary.update(title="左腿镜像学习 · 同坐姿对照", cover_ms=790,
                       lane_titles=[f"#{policies[0][1]['update']} 原策略", f"#{policies[1][1]['update']} 左腿镜像模仿"],
                       selected_gap_mm={str(ms):[float(d[np.argmin(abs(lane[:, nq]-ms))])
                                                 for d,lane in zip(wheel_distances, tracks, strict=True)]
                                        for ms in (400, 500, 600, 790)})
    elif args.frozen_review_clip:
        pairs = []
        for begin_ms in (200, 300, 400, 500):
            valid = ((track[..., nq] >= begin_ms) & (track[..., nq] < begin_ms + 100)
                     & (track[..., -1] == 0.) & (track[..., -2] > 0.))
            complete = valid.sum(axis=-1) == 10
            same_cases = complete.all(axis=0)
            distance = np.where(valid, separation, 0.).sum(axis=-1) / 10.
            paired = distance[:, same_cases]
            pairs.append(dict(begin_ms=begin_ms, end_ms=begin_ms+90, valid=complete.sum(axis=1).tolist(),
                              matched=int(same_cases.sum()),
                              median_mm=np.median(paired, axis=1).tolist() if same_cases.any() else None,
                              paired_delta_mm=float(np.median(paired[1] - paired[0])) if same_cases.any() else None))
        shown_ms = (300, 350, 400, 450, 500)
        summary.update(title="SuperMimic · 第 15 分钟冻结复评", cover_ms=400, paired_gap_windows=pairs,
                       review_seeds=list(seeds), lane_titles=[f"#{policies[0][1]['update']} 起点",
                                                             f"#{policies[1][1]['update']} 第 15 分钟"],
                       selected_gap_mm={str(ms):[float(d[np.argmin(abs(lane[:, nq]-ms))])
                                                 for d,lane in zip(wheel_distances, tracks, strict=True)]
                                        for ms in shown_ms})
    (args.out / "seated_video.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def render(args):
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    folder = args.out
    model = mujoco.MjModel.from_binary_path(str(folder / "frozen_visual.mjb"))
    data = mujoco.MjData(model)
    captures = np.load(folder / "seated_trace.npz")
    meta = json.loads((folder / "seated_video.json").read_text(encoding="utf-8"))
    single = meta.get("single", False)
    tracks = [captures[x] for x in (("after",) if single else ("before", "after"))]
    distance_track = captures["distance_mm"] if "distance_mm" in captures else None
    pitch_track = captures["pitch_telemetry"] if "pitch_telemetry" in captures else None
    return_wheels = captures["return_wheel_displacement_mm"] if "return_wheel_displacement_mm" in captures else None
    displacement = captures["wheel_displacement_mm"] if single and "wheel_displacement_mm" in captures else None
    reward_parts = captures["reward_parts"] if single and "reward_parts" in captures else None
    if reward_parts is not None:
        step_reward = reward_parts.sum(axis=1)
        total_reward = step_reward.cumsum()
        reward_labels = meta["reward_labels"]
    if distance_track is not None and distance_track.ndim == 1:
        distance_track = distance_track[None, :]
    font = {s: ImageFont.truetype("/mnt/c/Windows/Fonts/msyh.ttc", s) for s in (18, 21, 25, 32)}
    model.vis.headlight.ambient[:] = [.48, .48, .48]
    model.vis.headlight.diffuse[:] = [.78, .78, .78]
    for i in range(model.ngeom):
        name = (model.geom(i).name + model.body(int(model.geom_bodyid[i])).name).lower()
        if name == "floorworld":
            model.geom_rgba[i] = [.37, .41, .46, 1.]
        elif "base_link" in name:
            model.geom_rgba[i] = [.68, .77, .81, 1.]
        elif "right" in name or name.startswith(("r0_link", "r1_link")):
            model.geom_rgba[i] = [.14, .70, .93, 1.]
        elif "left" in name or name.startswith(("l0_link", "l1_link")):
            model.geom_rgba[i] = [.95, .53, .16, 1.]
    rgb = "#13202c"
    right_color, left_color, soft = "#5ddaff", "#ffb366", "#b9ccda"
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.azimuth, cam.elevation = 1.15, 106, 9
    cam.lookat[:] = [float(tracks[0][0, 0]) + .015, float(tracks[0][0, 1]), .13]
    stem = meta.get("output_stem", "wheel_center_single" if single else "getup_comparison")
    output = folder / (stem + ".mp4")
    temporary = output.with_suffix(".partial.mp4")
    width, height, panel_width, panel_height = (960, 620, 920, 420) if single else (1280, 542, 600, 344)
    reward_x = width + 12
    if reward_parts is not None:
        width += 380
    if pitch_track is not None:
        height += 34
    if return_wheels is not None:
        height += 34
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, panel_width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, panel_height)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "19", "-threads", "3",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    n = model.nq
    for track in tracks:
        track[track[:, n] <= 0., n + 5] = 0.
    base_id = model.body("base_link").id
    base_geoms = model.geom_pos[model.geom_bodyid == base_id]
    corners = np.array([[x, y, z]
                        for x in (base_geoms[:, 0].min(), base_geoms[:, 0].max())
                        for y in (base_geoms[:, 1].min(), base_geoms[:, 1].max())
                        for z in (base_geoms[:, 2].min(), base_geoms[:, 2].max() + .025)])
    title = meta.get("lane_titles", ("降噪前 · PPO #48", "低噪声终版"))
    frames = max(map(len, tracks))
    if "cover_ms" in meta:
        cover_index = int(np.argmin(np.abs(tracks[0][:, n] - meta["cover_ms"])))
    elif single:
        cover_index = int(np.argmax(tracks[0][:, n + 1]))
    elif "lane_titles" in meta:
        overlap = min(map(len, tracks))
        cover_index = int(np.argmax(tracks[0][:overlap, n + 1] - tracks[1][:overlap, n + 1]))
    else:
        cover_index = int(np.argmax(tracks[1][:, n + 5]))
    order = list(range(frames))
    pauses = meta.get("pauses_ms", [meta["pause_ms"]] if "pause_ms" in meta else [])
    pause_indices = {int(np.argmin(np.abs(tracks[0][:, n] - moment))) for moment in pauses}
    for pause_index in sorted(pause_indices, reverse=True):
        order[pause_index:pause_index] = [pause_index] * 20
    order.extend([frames - 1] * 30)
    with mujoco.Renderer(model, height=panel_height, width=panel_width) as renderer, \
         subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i in order:
            image = Image.new("RGB", (width, height), rgb)
            draw = ImageDraw.Draw(image)
            poses = [track[min(i, len(track)-1)] for track in tracks]
            if not meta.get("fixed_camera"):
                cam.lookat[:2] = np.mean([pose[:2] for pose in poses], axis=0)

            def label(x, y, msg, size=18, color="white"):
                draw.text((x, y), msg, fill=color, font=font[size])

            label(20, 12, meta.get("title", "完整坐姿起身仿真"), 32)
            subtitle = meta.get("subtitle", "同一初态 · 坐姿 {seat} · 关闭探索 · 0.3 倍速 · 蓝右橙左 · 镜头随两车平均位置移动 · 线框示意车架")
            label(20, 56, subtitle.format(seat=meta["seat"]), 18, soft)
            if reward_parts is not None:
                draw.rounded_rectangle((reward_x-10, 91, width-18, 542), radius=12, fill="#1d3040")
                label(reward_x+12, 105, "逐拍奖励 · 每 10 ms", 25)
                label(reward_x+12, 144, f"仿真时刻 {poses[0][n]:.0f} ms", 18, soft)
                for j, (name, value) in enumerate(zip(reward_labels, reward_parts[i], strict=True)):
                    color = right_color if value > 1.e-7 else left_color if value < -1.e-7 else soft
                    label(reward_x+12, 183 + 30*j, name)
                    label(reward_x+226, 183 + 30*j, f"{value:+.5f}", color=color)
                label(reward_x+12, 469, f"本拍 {step_reward[i]:+.5f}    累计 {total_reward[i]:+.4f}", 18)
                label(reward_x+12, 505, "蓝色为加分，橙色为扣分", 18, soft)
            for lane, frame in enumerate(poses):
                x = 20 + 640 * lane
                ms, belly_mm, right, left, belly_load, rear, contact, _, stop = frame[n:]
                label(x, 87, title[lane], 25)
                data.qpos[:] = frame[:n]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                outline = corners @ data.xmat[base_id].reshape(3, 3).T + data.xpos[base_id]
                scene = renderer.scene
                for j in range(8):
                    for axis in (1, 2, 4):
                        k = j ^ axis
                        if k <= j:
                            continue
                        geom = scene.geoms[scene.ngeom]
                        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                                           np.zeros(3), np.eye(3).ravel(), np.array([.52, .70, .80, .7]))
                        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .0013, outline[j], outline[k])
                        scene.ngeom += 1
                image.paste(Image.fromarray(renderer.render()), (x, 122))
                details = 132 + panel_height
                label(x, details, f"{ms/1000:.2f} s    车尾 {rear:+.0f} mm    腹部净空 {belly_mm:.1f} mm", 21)
                if distance_track is not None:
                    lane_distance = distance_track[lane]
                    distance = lane_distance[min(i, len(lane_distance) - 1)]
                    distance_label = "轮心前后错位" if single else "前后错位" if pitch_track is not None else "轮距"
                    label(x + (548 if single else 463), details,
                          f"{distance_label} {distance:.0f} mm", 25 if single else 18)
                loads = f"车腹 {belly_load:.0f}% 车重" + ("  接地" if contact else "")
                lr = displacement[min(i,len(displacement)-1)] if displacement is not None else None
                if lr is not None and np.isfinite(lr).all():
                    label(x, details + 32, f"右轮 {right:.0f}%  位移 {lr[0]:+.0f} mm", 18, right_color)
                    label(x+225, details + 32, f"左轮 {left:.0f}%  位移 {lr[1]:+.0f} mm", 18, left_color)
                    label(x+455, details + 32, loads, 18, soft)
                else:
                    label(x, details + 32, f"右轮 {right:.0f}%", 18, right_color)
                    label(x + 118, details + 32, f"左轮 {left:.0f}%", 18, left_color)
                    label(x + 236, details + 32, loads, 18, soft)
                if stop:
                    why = "髋角停机" if int(stop) & 1 else "姿态停机" if int(stop) & 4 else "保护停机"
                    label(x + (690 if displacement is not None else 463), details + 32, why, 18, left_color)
                elif meta.get("show_effective_share") and ms > 0:
                    share = min(right + left, 100. - belly_load)
                    label(x + 463, details + 32, f"双轮分重 {share:.0f}%", 18, soft)
                if pitch_track is not None:
                    pitch, outward = pitch_track[lane, min(i, len(pitch_track[lane]) - 1)]
                    label(x, details + 66, f"俯仰 {pitch:+.1f}°    向外俯仰速度 {outward:+.2f} rad/s", 18, soft)
                if return_wheels is not None:
                    wheel_track = return_wheels[lane]
                    r_mm, l_mm = wheel_track[min(i, len(wheel_track) - 1)]
                    label(x, details + 98, "轮心相对车架（自回落起）", 18, soft)
                    if np.isfinite(r_mm) and np.isfinite(l_mm):
                        label(x + 250, details + 98, f"右 {r_mm:+.0f} mm", 18, right_color)
                        label(x + 406, details + 98, f"左 {l_mm:+.0f} mm", 18, left_color)
                    else:
                        label(x + 250, details + 98, "等待回落", 18, soft)
            if i == cover_index:
                image.save(folder / (stem + ".png"))
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg did not encode the comparison")
    temporary.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for name in ("capture", "capture_direct"):
        collect = modes.add_parser(name)
        for key in ("inputs", "baseline", "final", "out"):
            collect.add_argument(f"--{key}", type=Path, required=key != "baseline" or name != "capture_direct")
        if name == "capture_direct":
            collect.add_argument("--single", action="store_true")
            collect.add_argument("--seed", type=int, default=669457)
            collect.add_argument("--case", type=int)
            collect.add_argument("--alignment-clip", action="store_true")
            collect.add_argument("--frozen-review-clip", action="store_true")
            collect.add_argument("--review-second-seed", type=int)
    writer = modes.add_parser("render")
    writer.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    {"capture": capture, "capture_direct": capture_direct, "render": render}[options.mode](options)
