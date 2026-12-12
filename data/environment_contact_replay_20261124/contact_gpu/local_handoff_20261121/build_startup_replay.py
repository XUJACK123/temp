"""Build the read-only H723 phase/pose replay and check its millisecond timing."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def build(firmware, output):
    here=Path(__file__).resolve().parent
    output.mkdir(parents=True,exist_ok=True)
    generated=output/"generated"
    user=firmware/"user"
    exporter=firmware/"tools/export_history_getup.py"
    subprocess.run([sys.executable,str(exporter),"--handoff-root",str(here),"--out",str(generated)],check=True)
    sources=[here/"replay_startup_samples.c",user/"startup_control.c",user/"algorithm/history_getup.c",
             user/"algorithm/rl.c"]
    reader=output/"replay_startup_samples"
    subprocess.run(["cc","-O2","-std=c11","-ffunction-sections","-fdata-sections",
                    "-Wl,--gc-sections","-DROBOT_HISTORY_GETUP","-DROBOT_HISTORY_GETUP_OUTPUT=0",
                    "-I"+str(user),"-I"+str(generated),*map(str,sources),"-lm","-o",str(reader)],check=True)
    model=json.loads((here/"inputs/wheelleg-rail-robust-probe-v1.json").read_bytes())
    samples=np.zeros((7000,18),dtype="<f4")
    samples[:,0]=1
    samples[:,4:10]=model["calibration"]["standing_default_rad"]
    samples[:,14:]=1
    samples[:50,10]=.7
    for drop, expected in [(False,(1100,-1,11400)),(True,(1100,1200,-1))]:
        if drop:
            samples[600,10]=.51
        raw=subprocess.run([str(reader)],input=samples.tobytes(),capture_output=True,check=True).stdout
        if tuple(map(int,raw.split()[1:4]))!=expected:
            raise ValueError(f"Firmware timing check failed: {raw!r}")
    bits=subprocess.run([str(reader),"--ready-stream"],input=samples.tobytes(),capture_output=True,check=True).stdout
    if len(bits)!=len(samples) or any(bits[:50]) or bits[50:600]!=bytes([1])*550 or bits[600:602]!=bytes([0,1]):
        raise ValueError("Firmware ready trace did not preserve a single invalid 2 ms sample")
    files=[*sources,exporter,user/"robot_config.h",generated/"history_getup_model.h",reader]
    (output/"native_build.json").write_text(json.dumps(
        {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("firmware",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    build(a.firmware,a.output)
