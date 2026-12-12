import json
import subprocess
import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


@torch.inference_mode()
def record(out, policy, factory, ref, config, teacher, env_type, arm, duplicate, summarize, seed):
    for attempt in range(1,7):
        env=env_type(factory,36,seed,ref)
        try:
            teacher.configure(env,config)
            arm(env,seed)
            duplicate(env,env.ids[7:8],env.ids[env.ids!=7])
            policy.reset_episode()
            folder=out/f"video_attempt_{attempt}"
            trace=teacher.SupportTrace(folder)
            trace.begin(env)
            poses=[]
            for tick in range(1251):
                trace.sample(env,(env.e.phase>0)&~env.done)
                poses.append(env.e.qpos.clone())
                if tick==1250 or bool(env.done.all()):
                    break
                env.step(policy.actor(env.history.flatten(1))[0].tanh(),1251)
            trace.finish(seed)
            with np.load(folder/f"seed_{seed}.npz") as f:
                samples=f["samples"]
            rows=[summarize(s,np.zeros((len(s),2)),7) for s in samples]
            lane=max(range(36),key=lambda i:rows[i]["stand_ms"])
            if rows[lane]["stand_ms"]<9000:
                continue
            q=torch.stack(poses)[:,lane].cpu().numpy()
            (out/"video_result.json").write_text(json.dumps(dict(attempt=attempt,lane=lane,**rows[lane])))
            render(out,env.e.mj,q,samples[lane])
            return
        finally:
            env.e.close()
    raise RuntimeError("No successful 9 s replay among six batches")


def render(out,model,q,s):
    model.vis.global_.offwidth=max(640,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(420,model.vis.global_.offheight)
    data=mj.MjData(model)
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.distance,cam.azimuth,cam.elevation=.88,74,-9
    opt=mj.MjvOption()
    opt.geomgroup[2]=0
    font=ImageFont.truetype("/mnt/c/Windows/Fonts/msyh.ttc",19)
    tmp=out/"case7.partial.mp4"
    cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x470","-r","25","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with mj.Renderer(model,height=420,width=640) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
        for i in range(0,len(q),4):
            data.qpos[:]=q[i]
            mj.mj_forward(model,data)
            cam.lookat[:]=[q[i,0],q[i,1],.14]
            renderer.update_scene(data,camera=cam,scene_option=opt)
            im=Image.new("RGB",(640,470),"#142331")
            im.paste(Image.fromarray(renderer.render()),(0,0))
            ImageDraw.Draw(im).text((14,431),f"Case 7   ·   仿真 {s[i,0]/1000:.2f} s   ·   腹高 {s[i,3]:.0f} mm   ·   原速",font=font,fill="white")
            writer.stdin.write(im.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoding failed")
    tmp.replace(out/"candidate23_case7.mp4")
