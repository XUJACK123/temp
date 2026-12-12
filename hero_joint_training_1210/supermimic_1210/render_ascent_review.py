"""Render actual recorded qpos. All extra geometry is confined to the renderer."""
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL","egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

folder=Path(__file__).resolve().parent/"whole_seated_prefix_audit_cuda/standing_campaign/case7_ascent_3h_1212/physical_review/video_564809"
BG="#0b1823"
Panel="#122635"
INK="#f2f7fa"
DIM="#afc2d1"
TEAL="#51e3c2"
GOLD="#ffb474"
BLUE="#61c3ff"
W,H=1400,864
RW,RH=662,382
IDENTITY=np.eye(3).ravel()
fonts={}

def label(d,xy,s,size=22,fill=INK,bold=False,anchor="lm"):
    key=(size,bold)
    if key not in fonts:
        name="msyhbd.ttc" if bold else "msyh.ttc"
        fonts[key]=ImageFont.truetype("/mnt/c/Windows/Fonts/"+name,size)
    d.text(xy,s,font=fonts[key],fill=fill,anchor=anchor)


class View:
    def __init__(self):
        m=self.model=mj.MjModel.from_binary_path(str(folder/"visual.mjb"))
        m.vis.global_.offwidth=max(m.vis.global_.offwidth,RW)
        m.vis.global_.offheight=max(m.vis.global_.offheight,RH)
        m.vis.headlight.ambient[:]=[.61,.61,.61]
        m.vis.headlight.diffuse[:]=[.65,.65,.65]
        m.vis.headlight.specular[:]=[.14,.14,.14]
        m.geom_rgba[0]=[.23,.30,.36,1.]
        m.geom_rgba[1:67]=[.54,.66,.72,1.]
        m.geom_rgba[67:69]=[.12,.76,.92,1.]
        m.geom_rgba[70:72]=[.98,.56,.20,1.]
        m.geom_rgba[[69,72]]=[.063,.093,.136,1.]
        self.data=mj.MjData(m)
        self.cam=cam=mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.distance,cam.azimuth,cam.elevation=1.04,77,-9
        self.opt=mj.MjvOption()
        self.opt.geomgroup[2]=0
        self.renderer=mj.Renderer(m,height=RH,width=RW,max_geom=350)
        self.line_color=np.array([.28,.39,.45,1.],dtype=np.float32)

    def add(self,typ,size,xyz,rgba,rot=IDENTITY):
        scene=self.renderer.scene
        g=scene.geoms[scene.ngeom]
        mj.mjv_initGeom(g,typ,np.array(size,dtype=float),np.asarray(xyz,dtype=float),
                       np.asarray(rot,dtype=float).flatten(),np.asarray(rgba,dtype=np.float32))
        scene.ngeom+=1
        return g

    def rod(self,a,b,radius,color):
        k=mj.mjtGeom.mjGEOM_CAPSULE
        g=self.add(k,[0,0,0],[0,0,0],color)
        mj.mjv_connector(g,k,radius,np.asarray(a),np.asarray(b))

    def frame(self,q):
        data=self.data
        data.qpos[:]=q
        mj.mj_normalizeQuat(self.model,data.qpos)
        mj.mj_forward(self.model,data)
        cam=self.cam
        root=data.xpos[1]
        wheels=data.xpos[[4,7]].mean(axis=0)
        focus=.77*root+.23*wheels
        cam.lookat[:]=[focus[0],focus[1],.163]
        self.renderer.update_scene(data,camera=cam,scene_option=self.opt)
        # Visual guides only. Ground grid is fixed in world coordinates at 10 cm intervals.
        T=mj.mjtGeom
        self.add(T.mjGEOM_BOX,[6,.01,1.7],[0,1.33,.88],[.092,.153,.204,1.])
        for j in range(-11,12):
            self.add(T.mjGEOM_BOX,[.00065,1.25,.0002],[j*.1,0,.0002],self.line_color)
        for j in range(-8,12):
            self.add(T.mjGEOM_BOX,[1.25,.00065,.0002],[0,j*.1,.0002],self.line_color)
        rot=data.xmat[1].reshape(3,3)
        p=lambda xyz:root+rot@np.array(xyz)
        metal=[.49,.64,.74,1.]
        # Mark the base frame and join the actual underside contact points into rails.
        for sign in (-1,1):
            pts=data.geom_xpos[1:67][self.model.geom_pos[1:67,1]*sign>0]
            pts=pts[np.argsort((pts-root)@rot[:,0])]
            for a,b in zip(pts,pts[1:]):
                self.rod(a,b,.0058,metal)
            for end,x in ((pts[0],-.2),(pts[-1],.2)):
                self.rod(end,p((x,sign*.138,-.043)),.005,metal)
            self.rod(p((-.20,sign*.138,-.043)),p((.20,sign*.138,-.043)),.007,metal)
            self.rod(p((0,sign*.138,-.043)),p((0,sign*.138,0)),.010,metal)
        self.add(T.mjGEOM_BOX,[.20,.132,.039],p((0,0,-.082)),[.23,.38,.50,.68],rot)
        self.rod(p((0,-.23,0)),p((0,.23,0)),.014,metal)
        for i,col in ((69,[.16,.80,.99,1]),(72,[1,.56,.20,1])):
            r=data.geom_xmat[i].reshape(3,3)
            hub=data.geom_xpos[i]
            self.add(T.mjGEOM_CYLINDER,[.033,.0135,0],hub,col,r)
            self.add(T.mjGEOM_CYLINDER,[.022,.0145,0],hub,[.19,.24,.30,1],r)
            self.add(T.mjGEOM_CYLINDER,[.0075,.0155,0],hub,metal,r)
            for side in (-1,1):
                self.rod(hub+r@np.array([.012,0,.016*side]),hub+r@np.array([.041,0,.016*side]),.0028,[.9,.94,1,1])
        return Image.fromarray(self.renderer.render())

def select(rows):
    # Choose an illustrative paired failure with a representative entry time.
    pairs=[]
    for k in range(0,len(rows),3):
        collection=rows[k:k+3]
        for a in collection:
            if a["arm"]=="initial" or a["bounded_ms"]<10000 or a["first_high"]<1510:
                continue
            if a["first_ms"]+10000>a["standing_intervals_ms"][0][1]:
                continue
            for b in collection:
                if b["guard"]==0 or b["guard"] is None or b["first_ms"] is not None or b["first_guard_ms"]>2600:
                    continue
                if b["first_loss"] is None or b["first_loss"]<=860:
                    continue
                rank=(a["arm"]!="m110", b["arm"]!="m180", b["first_loss"]<1450,
                      abs(a["first_ms"]-2470)+abs(a["first_high"]-1730)+abs(b["first_guard_ms"]-1910)*.25)
                pairs.append((rank,(a,b)))
    return min(pairs,key=lambda p:p[0])[1]


def load():
    import analyze_ascent_review as review
    examples,check=review.load(folder)
    print("video cohort",check)
    a,b=select(examples)
    (folder/"video_record.json").write_text(json.dumps(dict(seed=564809,checks=check,
        counts=review.by_arm(examples),vs_initial=review.pairs(examples),left=a,right=b),indent=2)+"\n")
    print("selected",a["pose"],a["arm"],a["first_high"],a["first_ms"],b["arm"],b["first_loss"],b["first_guard_ms"])
    lanes=[a["lane"],b["lane"]]
    q=np.load(folder/"motion.npy",mmap_mode="r")[lanes]
    with np.load(folder/"trace/seed_564809.npz") as f:
        s=f["samples"][lanes]
    assert np.array_equal(q[0,0],q[1,0])
    return (a,b),q,s


def drawplot(d,x,y,s,now,color,stop):
    begin,finish=x+56,x+RW-18
    lo,hi=y+8,y+81
    xpos=lambda i:begin+(finish-begin)*min(i,300)/300
    ypos=lambda h:hi-(hi-lo)*min(1,max(0,h/180))
    d.rectangle((xpos(86),lo,xpos(150),hi),fill="#24425a")
    for h in (0,80,160):
        d.line((begin,ypos(h),finish,ypos(h)),fill="#536c7c" if h==80 else "#274152")
        label(d,(begin-10,ypos(h)),str(h),15,DIM,anchor="rm")
    for t in (0,50,100,150,200,250,300):
        label(d,(xpos(t),hi+18),f"{t/100:.1f}s",15,DIM,anchor="mm")
    pt=[(xpos(i),ypos(v)) for i,v in enumerate(s[:min(stop,300)+1,3])]
    d.line(pt,fill="#536b79",width=2)
    k=min(now,len(pt)-1)
    if k:
        d.line(pt[:k+1],fill=color,width=3)
    px,py=pt[k]
    d.line((px,lo,px,hi),fill=color,width=1)
    d.ellipse((px-5,py-5,px+5,py+5),fill=color)


def caption(tick,a,b):
    if tick<62:
        return "先收腿，车腹仍在支撑。轮子短时减载和整车腾空是两回事。"
    if tick<86:
        return "腿收回后，车腹开始离地，重量转移到双轮。"
    if tick<111:
        return "两边都冲过 80 毫米，又回落。看轮载，0.94 秒时两边的轮子都短暂卸载。"
    if tick<133:
        return "看俯仰角速度。左侧逐渐稳住，右侧还在向前转动，车腹快速下降。"
    if tick<=150:
        return "右侧在 1.33 秒重新触地。左侧先保持双轮承重，随后平稳抬升。"
    if tick<a["first_high"]//10:
        return "纠偏已结束，原控制器继续抬升。左侧还没有双轮带载升到 80 毫米。"
    if tick<a["first_ms"]//10:
        return "80 毫米是带载抬升的标记。左侧还要升到约 131 毫米，才进入站立高度范围。"
    if tick<a["first_ms"]//10+1000:
        return f"左侧用 {a['first_ms']/1000:.2f} 秒进入严格站立。接下来计时 10 秒，检查能否持续站稳。"
    return f"左侧起身用时 {a['first_ms']/1000:.2f} 秒，随后连续站稳超过 10 秒，站立期间位移未超过 30 厘米。"


def compose(view,rows,q,s,tick,title,cache):
    a,b=rows
    canvas=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(canvas)
    label(d,(26,40),"从坐姿到站稳",35,INK,True)
    label(d,(289,44),f"第三类坐姿  /  同初态 {a['pose']:03d}  /  物理仿真",21,DIM)
    label(d,(1102,42),title,22,TEAL,True,"rm")
    label(d,(1371,39),f"仿真 {tick/100:05.2f} s",30,INK,True,"rm")
    for side,(row,color,x) in enumerate(zip(rows,(TEAL,GOLD),(26,712))):
        stop=(row["first_guard_ms"] or 15000)//10
        i=min(stop,tick)
        st=s[side,i]
        held=(i*10-a["first_ms"])/1000
        d.rounded_rectangle((x,84,x+RW,759),12,fill=Panel)
        name="长训前" if row["arm"]=="initial" else f"第 {int(row['arm'][1:])} 分钟版"
        label(d,(x+18,112),name,25,color,True)
        guard=bool(row["guard"]) and tick>=stop
        if guard:
            stage=f"{stop/100:.2f} s  触发保护，画面定格"
        elif side==0 and held>=0:
            stage=f"连续站稳  {held:.2f} s"
        elif row["first_loss"] is not None and i*10>=row["first_loss"]:
            stage=f"{row['first_loss']/1000:.2f} s  车轮离地超限"
        elif side==1 and st[4] and i>120:
            stage="车腹重新触地"
        elif side==0 and i*10>=row["first_high"]:
            stage="双轮承重，继续升高"
        elif 86<=i<=150 and row["applied"]:
            stage="起身纠偏中"
        elif i>150:
            stage="原控制器接续"
        elif i>=63:
            stage="向双轮转移重量"
        else:
            stage="收腿"
        label(d,(x+RW-18,112),stage,21,color if guard or (held>=0 and side==0) else INK,True,"rm")
        key=(side,i)
        if key not in cache:
            cache[key]=view.frame(q[side,i])
        canvas.paste(cache[key],(x,140))
        if not guard:
            del cache[key]
        rate=st[13]
        values=[("腹高",f"{st[3]:.0f} mm",color),("右轮载荷",f"{st[8]:.0%}",BLUE),
                ("左轮载荷",f"{st[9]:.0%}",GOLD),("俯仰角速度",f"{rate:+.2f} rad/s",INK)]
        for j,(key,value,shade) in enumerate(values):
            u=x+(18,166,316,466)[j]
            label(d,(u,550),key,18,DIM)
            label(d,(u,583),value,24,shade,True)
        label(d,(x+18,623),"腹高曲线  /  mm",17,DIM)
        label(d,(x+RW-18,623),"蓝底为纠偏时段  0.86 – 1.50 s",17,DIM,False,"rm")
        drawplot(d,x,638,s[side],i,color,stop)
    label(d,(27,792),caption(tick,a,b),25,INK,True)
    label(d,(28,837),"轮载为单轮法向力占整车重量的比例。车身框架仅作示意，关节与轮子按仿真记录回放。",18,DIM)
    label(d,(1370,837),"HERO    /    12.12",17,DIM,True,"rm")
    return canvas

def main():
    rows,q,s=load()
    v=View()
    cache={}
    try:
        if "--preview" in sys.argv:
            for tick in [0,100,165,185,247,276,1255]:
                compose(v,rows,q,s,tick,"关键段  0.25×",cache).save(folder/f"preview_{tick}.png")
            return
        frames=[(i,"原速回放  1×") for i in range(0,400,4)]
        frames.extend((i,"关键段慢放  0.25×") for i in range(64,280))
        frames.extend((i,"站稳验证  2×") for i in range(280,rows[0]["first_ms"]//10+1020,8))
        dest=folder/"hero_rise_comparison.mp4"
        tmp=dest.with_suffix(".partial.mp4")
        cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}",
             "-r","25","-i","-","-c:v","libx264","-crf","17","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for tick,title in frames:
                frame=compose(v,rows,q,s,tick,title,cache)
                proc.stdin.write(frame.tobytes())
            end=compose(v,rows,q,s,tick,"回放结束",cache)
            for _ in range(36):
                proc.stdin.write(end.tobytes())
            proc.stdin.close()
            if proc.wait()!=0:
                raise RuntimeError("video encoding failed")
        tmp.replace(dest)
        print(dest,flush=True)
    finally:
        v.renderer.close()


if __name__=="__main__":
    main()
