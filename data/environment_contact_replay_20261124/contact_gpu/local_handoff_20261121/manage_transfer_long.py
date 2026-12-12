"""Supervise the calibrated seated training job in WSL native storage and resume committed PPO state."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from transfer_recovery import digest, latest, save_json

HERE = Path(__file__).resolve().parent
DEFAULT = Path.home()/"zhongzhuang-wsl-gpu/runs/transfer_long_20261123/long"
BUNDLE = HERE/"inputs/wheelleg-field-rear-transfer-20261123.json"
FIELD_BUNDLE = HERE/"inputs/wheelleg-field-load-v1.json"
KEYS = ("update","samples","finish","passed","handoffs")


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def combined(left,right):
    result = {group:dict(counts) for group,counts in left.items()}
    for group,counts in right.items():
        target = result.setdefault(group,{})
        for name,value in counts.items():
            target[name] = target.get(name,0)+value
    return result


def temperature():
    try:
        value = subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=temperature.gpu",
                                         "--format=csv,noheader,nounits"],timeout=4,text=True)
        result = int(value.strip())
        return result if 0 < result < 130 else None
    except (OSError,ValueError,subprocess.SubprocessError):
        return None


def child_guard():
    ppid = os.getppid()
    if ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0) or ppid == 1 or os.getppid() != ppid:
        os._exit(125)


def track_temperature(s, t):
    s["temp_c"] = t
    s["hot"] = s["hot"] + 1 if t is not None and t >= 85 else 0
    s["missing"] = s["missing"] + 1 if t is None else 0
    if s["hot"] >= 3:
        s["thermal_latched"] = True
        return "thermal"
    return "sensor" if s["missing"] >= 3 else None


def make_field_bank(args, root):
    """Capture under the new motor response before starting the PPO job."""
    if not args.bank_source or not args.reference:
        raise ValueError("Field bank capture needs the source actor and rise reference")
    target = root/"field_bank"
    expected = dict(state="complete", environment_profile="field-load-v1",
                    bundle_sha256=digest(FIELD_BUNDLE), checkpoints_initial_sha256=digest(args.bank_source),
                    rise_reference_sha256=digest(args.reference))

    def verify(folder):
        proof = read(folder/"status.json")
        if (any(proof.get(k) != v for k,v in expected.items()) or proof.get("bank_cases",0) < 1
                or not (folder/"contact_bank.pt").is_file()):
            raise ValueError(f"Field bank or its capture provenance is incomplete in {folder}")

    if target.exists():
        verify(target)
        return target/"contact_bank.pt"
    with TemporaryDirectory(prefix=".field-bank-", dir=root) as tmp:
        capture = Path(tmp)/"capture"
        command = [sys.executable, "-u", str(HERE/"run_local_torque.py"), "--environment", "field-load-v1",
                   "--observation-mode", "board", "--randomization-profile", "mixed", "--anchored",
                   "--rise-reference", str(args.reference.resolve()), "--initial", str(args.bank_source.resolve()),
                   "--stability-curriculum", "--collect-contact-bank", "--num-envs", str(min(1536, args.envs)),
                   "--seed", "2026112391", "--out", str(capture)]
        subprocess.run(command, cwd=HERE, check=True)
        verify(capture)
        capture.rename(target)
    return target/"contact_bank.pt"


def run(args):
    root = args.root.expanduser().resolve()
    if root == Path("/mnt") or Path("/mnt") in root.parents:
        raise ValueError("Place the job on the WSL Linux filesystem for atomic local checkpoints")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"owner.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if getattr(args,"field_load_v1",False) and not args.bank and not (root/"controller.json").exists():
            args.bank = make_field_bank(args,root)
        controller(args,root)


def controller(args,root):
    path = root/"controller.json"
    s = read(path)
    field = getattr(args,"field_load_v1",False) or s.get("environment_profile") == "field-load-v1"
    bundle = FIELD_BUNDLE if field else BUNDLE
    environment = "field-load-v1" if field else "field-rear-transfer"
    if s and s["bundle"] != digest(bundle):
        raise ValueError("This run belongs to another environment; choose a new output directory")
    if not s:
        if not all([args.initial,args.bank,args.bank_source,args.reference]):
            raise ValueError("New jobs require actor, bank, bank-source and rise reference")
        paths = {k:str(getattr(args,k).resolve()) for k in ("initial","bank","bank_source","reference")}
        if args.initial_manifest:
            paths["initial_manifest"] = str(args.initial_manifest.resolve())
        if args.firmware_priority:
            if not args.firmware_header: raise ValueError("A firmware priority requires an exported header")
            paths["firmware_header"]=str(args.firmware_header.resolve())
        s = dict(paths=paths,hashes={k:digest(v) for k,v in paths.items()},bundle=digest(bundle),environment_profile=environment,
                 seed_offset=int(os.environ.get("WHEELLEG_STAGE_SEED_OFFSET","0")),state="starting",started=time.time(),deadline=time.time()+args.seconds,
                 envs=args.envs,thermal_latched=False,hot=0,missing=0,segments=[],
                 totals={k:0 for k in KEYS},failures=0,events=[],promotion=args.promotion,
                 night_course=getattr(args,"night_course",None),limit_updates=args.max_updates,handoff_priority=args.handoff_priority,firmware_priority=args.firmware_priority)
        save_json(path,s)
    elif s["state"] == "finished":
        return
    if getattr(args,"night_course",None) and args.night_course != s.get("night_course"):
        raise ValueError("This window already belongs to a different curriculum")
    paths=s["paths"]
    if s["bundle"]!=digest(bundle) or any(digest(v)!=s["hashes"][k] for k,v in paths.items()):
        raise ValueError("The environment, actor, reference or state bank changed")
    s["supervisor_pid"]=os.getpid()
    def publish(state):
        s.update(state=state,updated=time.time())
        save_json(path,s)
    def close_segment():
        idx=s.get("active")
        if idx is None:
            return False
        part=s["segments"][idx]
        evidence=latest(root/part["name"])
        if evidence:
            manifest,weights,meta=evidence
            if (meta["bundle_sha256"]!=s["bundle"] or
                    meta["rise_reference_sha256"]!=s["hashes"]["reference"]):
                raise ValueError("Segment checkpoint provenance mismatch")
            s.update(resume=str(manifest),weights=str(weights))
            s["totals"]={k:s["totals"][k]+meta[k] for k in KEYS}
            s["outcomes"] = combined(s.get("outcomes",{}),meta.get("transfer_outcomes",{}))
            part["committed_update"]=meta["update"]
        s.update(active=None,worker_pid=None)
        publish("checkpointed")
        return bool(evidence)
    previous_state=s["state"]
    if s.get("active") is not None:
        close_segment()
        s["events"].append({"supervisor_recovered":time.time()})
    if previous_state=="cooling":
        s["cooling"]=True
    if s["thermal_latched"] and s["envs"] > 2048:
        s.update(envs=2048, cooling=True)
    while time.time()<s["deadline"] and (not s.get("limit_updates") or s["totals"]["update"]<s["limit_updates"]):
        if s.get("cooling"):
            t=temperature()
            s["temp_c"]=t
            if t is None or t>80:
                publish("cooling")
                time.sleep(5)
                continue
            s.update(cooling=False,hot=0,missing=0)
        idx=len(s["segments"])
        name=f"segment_{idx+1:03d}_{s['envs']}"
        folder=root/name
        stop=root/(name+".stop")
        s["active"]=idx
        s["segments"].append(dict(name=name,envs=s["envs"]))
        publish("initializing")
        command=[sys.executable,"-u",str(HERE/"run_local_torque.py"),"--environment",environment,
                 "--observation-mode","board","--anchored","--randomization-profile","mixed",
                 "--rise-reference",paths["reference"],"--initial",s.get("weights",paths["initial"]),
                 "--contact-bank",paths["bank"],"--bank-source-actor",paths["bank_source"],
                 "--ppo-learning-rate","2e-5","--updates",
                 str(s["limit_updates"]-s["totals"]["update"] if s.get("limit_updates") else 1000000),
                 "--num-envs",str(s["envs"]),"--seed",str(23960+s.get("seed_offset",0)+idx),"--out",str(folder),
                 "--recovery-checkpoints","--local-stop-file",str(stop),"--local-deadline-unix",str(s["deadline"])]
        if s.get("night_course"):
            command += ["--night-course",s["night_course"]]
        if s.get("firmware_priority"):
            command += ["--firmware-priority",s["firmware_priority"],"--firmware-header",paths["firmware_header"]]
        elif s.get("handoff_priority"):
            command += ["--board-handoff-priority", s["handoff_priority"]]
        else:
            command += ["--field-transfer-curriculum"]
        if s.get("resume"):
            command += ["--resume-status",s["resume"]]
        elif paths.get("initial_manifest"):
            command += ["--resume-status",paths["initial_manifest"]]
        reason=None
        with (root/(name+".log")).open("ab",buffering=0) as log:
            job=subprocess.Popen(command,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,preexec_fn=child_guard)
            s["worker_pid"]=job.pid
            segment_start=time.time()
            stalled_since=None
            while job.poll() is None:
                condition = track_temperature(s, temperature())
                if condition == "thermal" or (condition and reason is None):
                    reason = condition
                if time.time()-segment_start>=1800 and reason is None:
                    reason="periodic_checkpoint"
                st=read(folder/"status.json")
                if time.time()-st.get("updated_unix",segment_start)>480:
                    if stalled_since is None:
                        stalled_since=time.time()
                    reason=reason or "worker_unresponsive"
                    if time.time()-stalled_since>120:
                        job.kill()
                else:
                    stalled_since=None
                if reason:
                    stop.touch(exist_ok=True)
                s.update(stop_reason=reason,worker_state=st.get("state"),stage_update=st.get("update",0))
                if st.get("transfer_outcomes"):
                    s["last_segment_outcomes"] = st["transfer_outcomes"]
                publish("saving" if reason else "training" if st.get("update",0)>0 else "initializing")
                try:
                    job.wait(5)
                except subprocess.TimeoutExpired:
                    pass
        status=read(folder/"status.json")
        if status.get("transfer_outcomes"):
            s["last_segment_outcomes"] = status["transfer_outcomes"]
        clean=job.returncode==0 and status.get("state") in ("complete","paused")
        if reason in ("thermal","sensor"):
            s["cooling"]=True
            if reason=="thermal":
                s["envs"]=min(s["envs"],2048)
        recovered=close_segment()
        if clean and not recovered:
            raise RuntimeError("Worker reported completion with no committed weights")
        s["segments"][idx].update(exit_code=job.returncode,reason=reason or status.get("state","lost"))
        if not clean:
            s["events"].append(dict(worker_exit=job.returncode,at=time.time(),recovered=recovered))
            s["failures"]=0 if recovered else s["failures"]+1
            if s["failures"]>=3:
                publish("error")
                raise RuntimeError("Three workers failed before committing an update; see segment log")
            if not recovered and s["envs"]>2048:
                s["envs"]=2048
            time.sleep(3)
        else:
            s["failures"]=0
        publish("cooling" if s.get("cooling") else "checkpointed")
    publish("finished")


def show(root):
    s=read(root/"controller.json")
    if not s:
        print("Waiting for training supervisor");return
    st={}
    if s.get("active") is not None:
        st=read(root/s["segments"][s["active"]]["name"]/"status.json")
    ep=st.get("episodes",{}).get("getup",{})
    count=s["totals"]["finish"]+ep.get("finish",0)
    passed=s["totals"]["passed"]+ep.get("passed",0)
    pct=f"{passed/count:.2%}" if count else "pending"
    print(f"{s['state']} | PPO {s['totals']['update']+st.get('update',0)} | "
          f"{s['totals']['samples']+st.get('samples',0):,} steps | {s['envs']} envs | "
          f"{max(0,s['deadline']-time.time())/3600:.2f} h left | "
          f"{s.get('temp_c')} C | >=85 C {s['hot']}/3 | thermal latch {s['thermal_latched']}")
    print(f"Training, all starts, complete rise + 10 s: {passed}/{count} ({pct})")
    for kind, stats in combined(s.get("outcomes",{}),st.get("transfer_outcomes",{})).items():
        n=stats["finished"]
        rate=f"{stats['balanced10s']/n:.2%}" if n else "pending"
        print(f"{kind} starts: {stats['held300']}/{stats['finished']} held >=300 ms; "
              f"{stats['balanced10s']}/{stats['finished']} balanced 10 s ({rate})")
        if "qualified_stand10" in stats:
            print(f"  + board: >=100 ms ready {stats['ready100ms']}/{n}, "
                  f"handed off {stats['board_handoffs']}/{n}, qualified 10 s {stats['qualified_stand10']}/{n}")
            if "firmware_10s" in stats:
                print(f"  2 ms firmware timer completed: {stats['firmware_10s']}/{n}; "
                      "qualified 10 s also requires continuous overlap with the simulation balance phase")
    print("Evidence before long training:",s.get("promotion"))
    current_checkpoint = latest(root/s["segments"][s["active"]]["name"]) if s.get("active") is not None else None
    print("Latest saved checkpoint:",str(current_checkpoint[1]) if current_checkpoint else s.get("weights","pending"),
          "| last heartbeat age:",round(time.time()-s.get("updated",s["started"])),"s")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("run","status","watch"))
    p.add_argument("--root",type=Path,default=DEFAULT)
    for key in ("initial","bank","bank-source","reference","initial-manifest"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--promotion")
    p.add_argument("--recipe",type=Path)
    p.add_argument("--seconds",type=int,default=7*3600)
    p.add_argument("--envs",type=int,default=5096)
    p.add_argument("--max-updates",type=int)
    p.add_argument("--field-load-v1", action="store_true", help="Train with the three-trial field calibration")
    p.add_argument("--night-course",choices=("support","brake","posture","handoff"))
    p.add_argument("--handoff-priority")
    p.add_argument("--firmware-priority")
    p.add_argument("--firmware-header",type=Path)
    p.add_argument("--interval",type=int,default=20)
    args=p.parse_args()
    if args.mode=="run":
        if args.recipe and not (args.root/"controller.json").is_file():
            recipe = json.loads(args.recipe.read_bytes())
            for key in ("initial","bank","bank_source","reference","initial_manifest"):
                if recipe.get(key):
                    setattr(args,key,Path(recipe[key]))
            args.promotion = recipe["promotion"]
        run(args)
    else:
        while True:
            show(args.root)
            if args.mode=="status" or read(args.root/"controller.json").get("state") in ("finished","error"):
                break
            time.sleep(max(2,args.interval))
