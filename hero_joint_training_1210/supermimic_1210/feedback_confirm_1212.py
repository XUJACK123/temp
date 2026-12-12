"""Out-of-sample confirmation of the frozen, preselected early knee action."""
from pathlib import Path
import hashlib
import numpy as np
import torch
import feedback_probe_1212 as probe
from standing_case24_screen import save_json

@torch.inference_mode()
def check(campaign,actor,factory,ref,config,teacher,env_type,arm):
    out=campaign/'feedback_probe_1212'
    prior=probe.read(out/'result.json')
    assert prior['script']==hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest()
    root=campaign/'case7_ascent_3h_1212'
    path=root/'minute_110.pt'
    assert prior['base_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    model,digest=probe.setup(root,actor,config)
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['physics']==config['physics']==prior['physics'] and state['case7_sha256']==digest
    model.load_state_dict(state['head'])
    model.eval().requires_grad_(False)
    device=next(model.parameters()).device
    g=state['seat_gate']
    gate=probe.SeatedFamilyGate(torch.tensor(g['centers'],device=device),torch.tensor(g['scale'],device=device),g['margin'])
    template=torch.tensor(probe.read(out/'template.json')['pitch_and_rate'],device=device)
    assert prior['template_sha256']==hashlib.sha256(template.cpu().numpy().tobytes()).hexdigest()
    labels=['base','repeat','early_knee_+1','late_knee_+1']
    table={k:prior['variants'][k] for k in labels}
    identity=dict(physics=config['physics'],base_sha256=prior['base_sha256'],paired_gyro=True,variants=table,
                  template_sha256=prior['template_sha256'],confirm='early_knee_+1',training=False)
    def create(actor,gate,indices):
        return probe.Pilot(actor,model,gate,indices,template,table)
    seed=565187
    rows=probe.run(out/'confirm',actor,factory,ref,config,teacher,env_type,arm,gate,dict.fromkeys(labels,model),
                   identity,seed,384,True,diagnostic=create)
    save_json(out/'confirm.json',dict(**identity,seed=seed,whole=probe.summary(rows),
             halves=[probe.summary([r for r in rows if r['pose']//192==k]) for k in [0,1]]))
