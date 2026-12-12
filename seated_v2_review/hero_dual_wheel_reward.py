"""Reward both wheels for holding body weight during the Hero rise."""

import torch


STEP_BUDGET = .020
WEIGHTS = (.20, .45, .25, .10)
FULL_LOAD_PER_WHEEL = .40
FULL_SKEW_M = .080
FULL_LOAD_DIFFERENCE = .30
SYNC_COST = .20
LOAD_DIFFERENCE_COST = .20
AIR_EVENT, AIR_STEP, AIR_CAP = .020, .002, .040
TERMINAL = .040


def wheel_terms(load, gap, belly, other, height, tilt, rate, skew, *, soft_entry=False):
    # Loads are fractions of body weight. Static share is 50% per side.
    near = ((.008 - gap.amax(1)) / .006).clamp(0., 1.)
    free = ~(belly | other)
    quality = (load.amin(1) / FULL_LOAD_PER_WHEEL).clamp(0., 1.)
    rising = ((height - .015) / .065).clamp(0., 1.)
    support = quality * free * near
    carry = STEP_BUDGET * WEIGHTS[1] * support * rising
    roll, pitch = tilt.unbind(1)
    quiet = torch.exp(-(roll / .105).square() - (pitch / .14).square()
                      - rate.square().sum(1) / 1.5**2)
    balance = STEP_BUDGET * WEIGHTS[2] * support * rising * quiet
    clearance = STEP_BUDGET * WEIGHTS[3] * support * ((height - .050) / .030).clamp(0., 1.)

    # Fade the costs in as the belly clears. A wheel that unloads must not
    # disable either cost while the robot is still above the floor.
    start, full, skew_cap = (.035, .080, .120) if soft_entry else (.015, .060, FULL_SKEW_M)
    engagement = ((height - start) / (full - start)).clamp(0., 1.) * free
    sync = STEP_BUDGET * SYNC_COST * engagement * (skew.abs() / skew_cap).clamp_max(1.)
    difference = (load[:, 0] - load[:, 1]).abs()
    imbalance = STEP_BUDGET * LOAD_DIFFERENCE_COST * engagement
    imbalance *= (difference / FULL_LOAD_DIFFERENCE).clamp_max(1.)
    return carry, balance, clearance, sync, imbalance


ALIGNED_WEIGHTS = (.20, .35, .20, .10, .15)
ALIGNED_IMBALANCE = {"paired": .20, "alignment": .10}


def aligned_terms(load, gap, belly, other, height, tilt, rate, skew, old_skew, hold, profile):
    carry, balance, clearance, _, _ = wheel_terms(load, gap, belly, other, height, tilt, rate, skew)
    # Keep the lighter wheel's support as a condition for alignment credit.
    supported = carry / (STEP_BUDGET * WEIGHTS[1])
    held = .65 + .35 * (hold / 12.).clamp(0., 1.)
    carry = carry * (ALIGNED_WEIGHTS[1] / WEIGHTS[1]) * held
    balance = balance * (ALIGNED_WEIGHTS[2] / WEIGHTS[2]) * held
    distance = skew.abs()
    alignment = STEP_BUDGET * ALIGNED_WEIGHTS[4] * supported * (1. - (distance / .100).clamp(0., 1.))
    projected = distance + (3. * (distance - old_skew.abs()).clamp_min(0.)).clamp_max(.040)
    engagement = ((height - .015) / .045).clamp(0., 1.) * ~(belly | other)
    sync = STEP_BUDGET * SYNC_COST * engagement * (projected / .120).clamp(0., 1.)
    difference = (load[:, 0] - load[:, 1]).abs()
    imbalance = STEP_BUDGET * ALIGNED_IMBALANCE[profile] * engagement
    imbalance *= (difference / FULL_LOAD_DIFFERENCE).clamp(0., 1.)
    return carry, balance, clearance, sync, imbalance, alignment


def audit_alignment(profile):
    load = torch.tensor([[.50,.50],[.50,.50],[.50,.50],[.70,.30],[.8,0.],[.0,.0],[.50,.50]])
    height = torch.tensor([.090,.090,.090,.090,.090,.090,.001])
    zero = torch.zeros_like(load)
    touch = height < .015
    skew = torch.tensor([.010,.055,.055,.055,.055,.055,.055])
    old_skew = torch.tensor([.010,.055,.040,.055,.055,.055,.055])
    terms = aligned_terms(load,zero,touch,torch.zeros_like(touch),height,zero,zero,skew,
                          old_skew,torch.full_like(height,12.),profile)
    carry,balance,lift,sync,imbalance,aligned = terms
    scores = carry+balance+lift+aligned-sync-imbalance
    assert scores[0]>scores[1]>scores[2]>scores[4]
    assert scores[1]>scores[3]>scores[4] and scores[6]==0. and aligned[4]==aligned[5]==0.
    return dict(weights=ALIGNED_WEIGHTS, step_budget=STEP_BUDGET, skew_cap_mm=120.,
                full_load_per_wheel=FULL_LOAD_PER_WHEEL, sync_cost=SYNC_COST,
                load_difference_cost=ALIGNED_IMBALANCE[profile], full_load_difference=FULL_LOAD_DIFFERENCE,
                penalty_height_mm=(15,60), alignment_positive_zero_mm=100.,
                examples=dict(zip(("aligned","offset","opening_offset","unequal","unloaded","air","seated"),
                                  scores.tolist(),strict=True)))


SETTLING_WEIGHTS = {
    "load_first": (.20,.42,.28,.05,.05),
    "pitch_first": (.20,.32,.38,.05,.05),
    "catch_hold": (.20,.42,.28,.05,.05),
    "stand_capture": (.20,.42,.28,.05,.05),
    "weak_capture": (.20,.42,.28,.05,.05),
    "upright_rate": (.20,.42,.28,.05,.05),
}
USES_WEAK_LOAD_FORECAST = ("weak_capture", "upright_rate")
USES_HIGH_SETTLING = ("stand_capture", *USES_WEAK_LOAD_FORECAST)
USES_PREVIOUS_CLEARANCE = ("catch_hold", *USES_HIGH_SETTLING)


def settling_terms(load, old_load, gap, belly, other, height, tilt, rate, skew, old_skew,
                   hold, has_carried, profile, *, old_height=None):
    _,load_weight,pitch_weight,height_weight,align_weight = SETTLING_WEIGHTS[profile]
    free = ~(belly | other)
    near = ((.008-gap.amax(1))/.006).clamp(0.,1.)
    raised = ((height-.015)/.045).clamp(0.,1.)
    weak = load.amin(1)
    total = load.sum(1)
    support = (weak / FULL_LOAD_PER_WHEEL).clamp(0.,1.)
    # Give the transition a continuous score, while making the 55% total
    # and individual 12% boundaries matter even for an even left/right split.
    retention = torch.minimum(((total-.40)/.15).clamp(0.,1.),
                              ((weak-.06)/.06).clamp(0.,1.))
    task = free * near * raised
    carried = task * support * (.40+.60*retention)
    duration = .70+.30*(hold/12.).clamp(0.,1.)
    carry = STEP_BUDGET*load_weight*carried*duration

    roll,pitch = tilt.unbind(1)
    roll_rate,pitch_rate = rate.unbind(1)
    projected_pitch = pitch + .070*pitch_rate
    posture = 1./(1.+(roll/.13).square()+(roll_rate/1.8).square()
                  +(projected_pitch/.22).square()+(pitch_rate/2.6).square())
    if profile == "upright_rate":
        upright_height = ((height-.090)/.040).clamp(0.,1.)
        angular_speed = rate.abs().amax(1)
        settled = 1. / (1. + (angular_speed/.50).pow(4))
        posture *= 1. - upright_height*(1. - settled)
    # During catch, both-wheel contact at reduced load still earns a useful
    # pitch signal. The stiffer hold objective remains in the carry term.
    prebalance = torch.minimum((weak/.16).clamp(0.,1.),(total/.55).clamp(0.,1.))
    balance = STEP_BUDGET*pitch_weight*task*prebalance*posture*retention
    clearance = STEP_BUDGET*height_weight*carried*((height-.050)/.030).clamp(0.,1.)

    distance = skew.abs()
    alignment = STEP_BUDGET*align_weight*carried*(1.-(distance/.100).clamp(0.,1.))
    projected_skew = distance+(3.*(distance-old_skew.abs()).clamp_min(0.)).clamp_max(.040)
    engagement = raised * free
    sync = STEP_BUDGET*.12*engagement*(projected_skew/.120).clamp(0.,1.)
    imbalance = STEP_BUDGET*.10*engagement
    imbalance *= ((load[:,0]-load[:,1]).abs()/FULL_LOAD_DIFFERENCE).clamp(0.,1.)

    preview = total+(2.*(total-old_load.sum(1)).clamp_max(0.)).clamp_min(-.25)
    warning = ((.55-preview)/.18).clamp(0.,1.)
    failed_load = torch.maximum(((.55-total)/.12).clamp(0.,1.),((.12-weak)/.12).clamp(0.,1.))
    lost = engagement * has_carried * (.001*warning+.003*failed_load)
    if profile in USES_PREVIOUS_CLEARANCE:
        # Clearance can collapse under fast pitch while both wheels remain loaded.
        raised_before = ((old_height-.050)/.030).clamp(0.,1.)
        descent = ((old_height-height-.001)/.007).clamp(0.,1.)
        lost = lost + .003*has_carried*raised_before*descent
    if profile in USES_HIGH_SETTLING:
        height_speed = (height-old_height)*100.
        slow_down = ((height-.080)/.050).clamp(0.,1.)
        speed_limit = .55-.25*slow_down
        excess = ((height_speed-speed_limit)/.45).clamp(0.,1.)
        lost = lost+.003*has_carried*((height-.070)/.025).clamp(0.,1.)*excess
        # Retain the reason to rise after clearing 80 mm. Extra credit
        # requires both wheels and low vertical and angular velocity.
        upright_band = ((height-.100)/.045).clamp(0.,1.)*((.195-height)/.025).clamp(0.,1.)
        quiet_height = 1./(1.+(height_speed/.23).square())
        clearance = clearance+.002*carried*upright_band*quiet_height*posture*duration
    if profile in USES_WEAK_LOAD_FORECAST:
        # The total can stay high while one side is about to unload.
        next_load = load+(2.*(load-old_load)).clamp(-.18,0.)
        weak_warning = ((.18-next_load.amin(1))/.16).clamp(0.,1.)
        transfer_band = ((height-.018)/.025).clamp(0.,1.)*((.110-height)/.035).clamp(0.,1.)
        lost = lost+.0018*has_carried*free*near*transfer_band*weak_warning
    return carry,balance,clearance,sync,imbalance,alignment,lost


def audit_settling(profile):
    names=("steady","caught_fast","catch_in_progress","total_loss","even_unloaded",
           "one_side","seated","airborne")
    load=torch.tensor([[.50,.50],[.50,.50],[.34,.31],[.28,.23],[.16,.16],[.65,.01],[0.,0.],[0.,0.]])
    old_load=load.clone()
    old_load[3:6]=torch.tensor([.32,.29])
    gap=torch.zeros_like(load)
    gap[7]=.020
    height=torch.tensor([.085,.085,.060,.085,.085,.085,.001,.090])
    tilt=torch.zeros_like(load)
    speed=torch.zeros_like(load)
    tilt[1,1]=.06
    tilt[2,1]=.17
    speed[1,1]=-3.4
    speed[2,1]=-3.4
    skew=torch.full_like(height,.020)
    carry,balance,lift,sync,imbalance,alignment,loss=settling_terms(
        load,old_load,gap,height<.015,torch.zeros_like(height).bool(),height,tilt,speed,skew,skew,
        torch.full_like(height,12.),height>.015,profile,old_height=height)
    net=carry+balance+lift+alignment-sync-imbalance-loss
    assert net[0]>net[1]>net[3]>net[4] and net[2]>0.
    assert balance[2]>.0005 and net[6]==0. and net[7]<0.
    if profile in USES_PREVIOUS_CLEARANCE:
        falling=settling_terms(load[:1],old_load[:1],gap[:1],height[:1]<.015,
                               torch.zeros_like(height[:1]).bool(),height[:1],tilt[:1],speed[:1],
                               skew[:1],skew[:1],torch.full_like(height[:1],12.),height[:1]>.015,
                               profile,old_height=height[:1]+.009)[-1]
        torch.testing.assert_close(falling,torch.full_like(falling,.003))
    if profile in USES_HIGH_SETTLING:
        high = torch.tensor([.148,.148,.112,.112])
        prior = high-torch.tensor([0.,.009,.001,.008])
        wheels = torch.full((4,2),.50)
        zero = torch.zeros_like(wheels)
        flags = torch.zeros_like(high,dtype=torch.bool)
        track = settling_terms(wheels,wheels,zero,flags,flags,high,zero,zero,high*0.,high*0.,
                               high*0.+12,~flags,profile,old_height=prior)
        hi_carry,hi_balance,hi_clear,_,_,hi_align,hi_loss = track
        high_net = hi_carry+hi_balance+hi_clear+hi_align-hi_loss
        assert high_net[0]>high_net[2]>high_net[3] and high_net[0]>high_net[1]
    if profile in USES_WEAK_LOAD_FORECAST:
        # Preserve the gross load and current load, vary only the weak-side trend.
        load=load.new_tensor([[.20,.43],[.20,.43]])
        old=load.new_tensor([[.26,.37],[.18,.45]])
        zero=load.new_zeros(load.shape)
        height=load.new_full((2,),.058)
        clear=torch.ones_like(height,dtype=torch.bool)
        new=settling_terms(load,old,zero,~clear,~clear,height,zero,zero,height*0.,height*0.,
                           height*0.+8,clear,profile,old_height=height)[-1]
        old_profile=settling_terms(load,old,zero,~clear,~clear,height,zero,zero,height*0.,height*0.,
                                   height*0.+8,clear,"stand_capture",old_height=height)[-1]
        assert new[0]>old_profile[0] and new[1]==old_profile[1]
    rate_examples = None
    if profile == "upright_rate":
        speeds = torch.tensor([.10, .30, .50, .80])
        flat = torch.zeros((len(speeds),2))
        rates = torch.stack((torch.zeros_like(speeds), speeds), dim=1)
        wheels = flat+.50
        supported = torch.ones_like(speeds,dtype=torch.bool)
        high = speeds.new_full(speeds.shape,.140)
        approach = speeds.new_full(speeds.shape,.085)

        def rate_score(height, version):
            return settling_terms(wheels,wheels,flat,~supported,~supported,height,flat,rates,
                                  speeds*0.,speeds*0.,speeds*0.+12,supported,version,old_height=height)[1]

        high_scores = rate_score(high,profile)
        old_scores = rate_score(high,"weak_capture")
        assert bool((high_scores.diff()<0.).all()) and high_scores[2]<old_scores[2]*.51
        torch.testing.assert_close(rate_score(approach,profile),rate_score(approach,"weak_capture"))
        rate_examples = dict(pitch_rate_rad_s=speeds.tolist(), old=old_scores.tolist(), new=high_scores.tolist())
    result = dict(weights=SETTLING_WEIGHTS[profile],step_budget=STEP_BUDGET,
                full_load_per_wheel=FULL_LOAD_PER_WHEEL, sync_cost=.12,load_difference_cost=.10,
                full_load_difference=FULL_LOAD_DIFFERENCE,skew_cap_mm=120.,support_loss_per_step=.004,
                descent_cost_per_step=.003 if profile in USES_PREVIOUS_CLEARANCE else 0.,
                rise_speed_cost_per_step=.003 if profile in USES_HIGH_SETTLING else 0.,
                quiet_high_bonus_per_step=.002 if profile in USES_HIGH_SETTLING else 0.,
                weak_forecast_per_step=.0018 if profile in USES_WEAK_LOAD_FORECAST else 0.,
                examples={name:dict(net=float(net[i]),balance=float(balance[i]),loss=float(loss[i]))
                          for i,name in enumerate(names)})
    if rate_examples is not None:
        result["high_rate_examples"] = rate_examples
    return result


def audit(*, soft_entry=False):
    names = ("seated", "steady", "slight_skew", "offset", "off", "one_sided",
             "at_cap", "tilted", "underloaded")
    load = torch.tensor([[.4,.4],[.4,.4],[.4,.4],[.4,.4],[0.,0.],[.9,.1],
                         [.55,.25],[.4,.4],[.3,.3]])
    gap = torch.zeros_like(load)
    gap[4] = .035
    height = torch.tensor([.001,.080,.080,.080,.100,.080,.080,.080,.080])
    belly = height < .015
    pose = torch.zeros_like(load)
    pose[7,1] = .18
    skew_cap = .120 if soft_entry else FULL_SKEW_M
    skew = torch.tensor([.05,0.,.001,.040,.040,.080,skew_cap,0.,0.])
    carry, balance, clearance, sync, imbalance = wheel_terms(
        load,gap,belly,torch.zeros_like(belly),height,pose,torch.zeros_like(load),skew,
        soft_entry=soft_entry)
    total = carry+balance+clearance-sync-imbalance
    torch.testing.assert_close(carry[1], torch.tensor(.009))
    torch.testing.assert_close(sync[6], torch.tensor(.004))
    torch.testing.assert_close(imbalance[6], torch.tensor(.004))
    assert 0. < sync[2] < sync[3] < sync[6]
    assert total[1] > total[2] > total[3] > total[5]
    assert total[1] > total[7] and carry[1] > carry[8]
    assert total[0] == 0. and carry[4] == balance[4] == clearance[4] == 0.
    return dict(weights=WEIGHTS, step_budget=STEP_BUDGET, full_load_per_wheel=FULL_LOAD_PER_WHEEL,
                skew_cap_mm=1000*skew_cap, full_load_difference=FULL_LOAD_DIFFERENCE,
                penalty_height_mm=(35,80) if soft_entry else (15,60),
                sync_cost=SYNC_COST, load_difference_cost=LOAD_DIFFERENCE_COST,
                air_event=AIR_EVENT, air_step=AIR_STEP, air_cap=AIR_CAP, terminal=TERMINAL,
                examples={name: dict(carry=float(carry[i]), balance=float(balance[i]),
                                     clearance=float(clearance[i]), sync_cost=float(sync[i]),
                                     imbalance_cost=float(imbalance[i]), total=float(total[i]))
                          for i,name in enumerate(names)})
