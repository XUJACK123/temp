"""Fit and check a short-horizon model for Hero's six PD-target actions."""

from copy import deepcopy

import torch

from supermimic_dynamics import Dynamics, Value, update_actor
from train_hero_grounded_cycle import TERMINAL, task_terms
from train_pure_rl import save_json


def model_state(env):
    e=env.e
    wheel,belly,other=e._contact_values()
    share=(e.contacts.data.net_forces_w[:,e.belly_contact,2]/e.weight).clamp(0.,2.)
    # The first eight entries follow the shared contact model layout.
    return torch.column_stack((wheel,share,10.*e._clearance(),10.*env.wheel_ground_gap(),belly,other,
        env.angles(e.qpos[:,3:7])[:,:2],e.qvel[:,:3],e.qvel[:,3:6]/10.,
        e.qpos[:,7:],e.qvel[:,6:]/10.,e.motor_response.value/e.cap,
        env.grounded_ticks[:,0]/10.,env.elapsed/100.))


def sample_sequences(records, rng, size, length):
    samples=[]
    for _ in range(len(records)):
        record=records[int(torch.randint(len(records),(),generator=rng))]
        load=record['state'][:,:,0:2].amin(2)
        physical=record['state'][:,:,3]
        # Include the transfer window plus the carry, settle and release states.
        region=((load>=.04)&(physical>=.04)) | ((record['state'][:,:,-1]>=.35)&(record['state'][:,:,-1]<=1.05))
        region &= record['live']
        region[-length:]=False
        starts=region.nonzero()
        if not len(starts):
            continue
        wanted=max(1,size//len(records))
        ids=starts[torch.randint(len(starts),(wanted,),generator=rng)]
        steps=ids[:,0,None]+torch.arange(length,device=ids.device)
        lanes=ids[:,1,None]
        valid=record['live'][steps,lanes].all(1)
        samples.append({key:value[steps[valid],lanes[valid]].float() for key,value in record.items()
                        if key not in ('live','ended')})
        samples[-1]['ended']=record['ended'][steps[valid],lanes[valid]]
    if not samples or not any(len(item['action']) for item in samples):
        raise ValueError('No live Hero transfer windows in the probe')
    return {key:torch.cat([part[key] for part in samples]) for key in samples[0]}


def grounded_value(state):
    lift,balance,brake,_=task_terms(state[:,:2].clamp_min(0.),.1*state[:,4:6],
        state[:,6]>.5,state[:,7]>.5,.1*state[:,3],state[:,8:10],10.*state[:,13:15],
        state[:,12],10.*state[:,34].clamp_min(0.))
    return lift+balance-brake-.012*both_wheels_airborne(state)


def both_wheels_airborne(state):
    return (state[:,4:6].amin(1)>.08)&(state[:,:2].sum(1)<.12)&(state[:,3]>.15)


@torch.no_grad()
def validate(model, record, cases, length):
    options=record['action'].shape[1]//cases
    motion=(record['action']-record['action'][:,:cases].repeat(1,options,1)).abs().amax(2)
    act=motion.reshape(-1,options,cases)[:,1:].amax(1)
    active=(act>.012).nonzero()
    rows=[]
    ground_truth, predicted=[],[]
    contact_error, gap_error=[],[]
    real_air, predicted_air=[],[]
    if not len(active):
        return dict(comparisons=0,accuracy=None)
    # Assess one window per starting pose and do not let repeated snapshots dominate.
    for case in active[:,1].unique().tolist():
        ticks=active[active[:,1]==case,0]
        tick=int(ticks[0])
        if tick+length>=len(record['action']):
            continue
        lanes=torch.arange(options,device=act.device)*cases+case
        if not bool(record['live'][tick,lanes].all()):
            continue
        # All interventions begin from a matching observation and physical state.
        state=record['state'][tick,lanes].float()
        if (state-state[:1]).abs().max()>.06:
            continue
        frame=record['history'][tick,lanes,-32:].float()
        true=torch.zeros(options,device=act.device)
        estimate=true.clone()
        actual_event=true.bool()
        forecast_event=true.bool()
        final_true=torch.zeros_like(state)
        for i in range(length):
            state,frame,_,failure,_=model(state,frame,record['action'][tick+i,lanes].float(),
                                          record['state_context'][tick+i,lanes].float())
            final_true=record['next_state'][tick+i,lanes].float()
            true+=grounded_value(final_true)-.05*record['ended'][tick+i,lanes]
            estimate+=grounded_value(state)-.05*(failure.sigmoid()>.5)
            actual_event |= both_wheels_airborne(final_true)
            forecast_event |= both_wheels_airborne(state)
        contact_error.append((state[:,:2]-final_true[:,:2]).abs().mean())
        gap_error.append((state[:,4:6]-final_true[:,4:6]).abs().mean()*100.)
        real_air.extend(actual_event.cpu().tolist())
        predicted_air.extend(forecast_event.cpu().tolist())
        a,b=torch.triu_indices(options,options,1,device=act.device)
        diff=true[a]-true[b]
        confident=diff.abs()>.004
        ground_truth.extend(diff[confident].sign().cpu().tolist())
        predicted.extend((estimate[a]-estimate[b])[confident].sign().cpu().tolist())
        rows.append(dict(case=case,tick=tick,comparisons=int(confident.sum())))
    air_positive=sum(real_air)
    forecast_positive=sum(predicted_air)
    hit=sum(a and b for a,b in zip(real_air,predicted_air,strict=True))
    return dict(cases=rows,comparisons=len(ground_truth),
        accuracy=sum(a==b for a,b in zip(ground_truth,predicted,strict=True))/len(ground_truth) if ground_truth else None,
        wheel_load_mean_absolute_error=float(torch.stack(contact_error).mean()) if contact_error else None,
        wheel_gap_mean_absolute_error_mm=float(torch.stack(gap_error).mean()) if gap_error else None,
        airborne_events=air_positive,
        airborne_recall=hit/air_positive if air_positive else None,
        airborne_precision=hit/forecast_positive if forecast_positive else None)


def fit(train, checks, cases, out, physics, actor_hash):
    torch.manual_seed(498301)
    cpu=torch.Generator().manual_seed(498301)
    seed_batch=sample_sequences(train,cpu,192,4)
    device=train[0]['state'].device
    model=Dynamics(seed_batch['state'].shape[-1],6).to(device)
    model.fit_scale(seed_batch)
    optimizer=torch.optim.Adam(model.parameters(),lr=4e-4)
    measured=[]
    for step in range(160):
        batch=sample_sequences(train,cpu,192,4 if step<80 else 8)
        optimizer.zero_grad(set_to_none=True)
        loss=model.loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        if step%20==19:
            measured.append(dict(step=step+1,loss=float(loss.detach())))
            print('Hero world fit',step+1,measured[-1]['loss'],flush=True)
    checks=[validate(model,record,cases,8) for record in checks]
    save_json(out/'hero_world_validation.json',dict(physics=physics,actor_hash=actor_hash,steps=measured,
        validation=checks,semantics='six closed-loop PD targets',horizon_ms=80))
    torch.save(dict(model=model.state_dict(),physics=physics,actor_hash=actor_hash),out/'hero_world.pt')
    return model,checks


class SupportedImagination:
    """Smooth contact release for gradients inside an already loaded rollout."""

    bootstrap_imagination=False

    def termination_cost(self, memory):
        return memory[:,0].new_full((len(memory),),TERMINAL)

    def whole_step(self, state, memory):
        allowed=torch.zeros_like(state[:,0],dtype=torch.bool)
        loads=state[:,:2].clamp(0.,2.)
        lift,balance,brake,_=task_terms(loads,.1*state[:,4:6],allowed,allowed,
            .1*state[:,3],state[:,8:10],10.*state[:,13:15],state[:,12],10.*state[:,34].clamp(0.,2.))
        clear=(1.-state[:,6:8].clamp(0.,1.)).prod(1)
        absent=(1.-loads.sum(1)/.25).clamp(0.,1.)
        gap=((state[:,4:6].amin(1)-.065)/.070).clamp(0.,1.)
        in_air=gap*absent
        return torch.stack((clear*lift,clear*balance,-brake,-.012*in_air),1),memory


def imagination_eligible(reports):
    return all(r['comparisons']>=12 and r['accuracy']>=.80 and
        r['wheel_load_mean_absolute_error']<=.12 and r['wheel_gap_mean_absolute_error_mm']<=6.
        and r['airborne_events']>=3 and r['airborne_recall']>=.80 and r['airborne_precision']>=.80
        and sum(case['comparisons']>0 for case in r['cases'])>=2 for r in reports)


def propose_actor(model, actor, records):
    candidate=deepcopy(actor)
    ref=deepcopy(actor).requires_grad_(False)
    device=next(candidate.parameters()).device
    critic=Value(model.state_dim,6,memory_dim=1).to(device)
    optimizer=torch.optim.Adam(candidate.parameters(),lr=4e-6)
    value_opt=torch.optim.Adam(critic.parameters(),lr=8e-5)
    profile=SupportedImagination()
    starts,anchors=[],[]
    for record in records:
        state=record['state'].float()
        ready=(state[:,:,3]>=.15)&(state[:,:,:2].amin(2)>=.08)&(state[:,:,:2].sum(2)>=.42)
        ready&=(state[:,:,4:6].amax(2)<=.06)&(state[:,:,6:8].amax(2)<.5)&record['live']
        ready[-8:]=False
        starts.append({k:record[k][ready] for k in ('state','history','state_context')})
        early=record['live']&(state[:,:,-1]<.60)
        anchors.append(record['history'][early])
    pool={k:torch.cat([t[k] for t in starts]) for k in starts[0]}
    if len(pool['state'])<48:
        return None,[]
    anchors=torch.cat(anchors)
    trace=[]
    for _ in range(20):
        sampled=torch.randint(len(pool['state']),(128,),device=device)
        initial={k:v[sampled,None].float() for k,v in pool.items()}
        initial['memory']=torch.zeros((len(sampled),1,1),device=device)
        chosen=anchors[torch.randint(len(anchors),(128,),device=device),None].float()
        trace.append(update_actor(candidate,ref,model,critic,optimizer,value_opt,initial,{'history':chosen},
            8,None,None,reward_profile=profile,anchor_weight=2.5,fit_value=False))
    return candidate,trace
