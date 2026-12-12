from calibrate_seated_field import *
out=HERE/"runs/field_calibration_20261122"
def trace(tail):
    ep=read(FIELD/('history_getup_supported_20261122_'+tail)/'episode.json')['samples']
    stop=next(s['tick_ms'] for s in ep if s['inhibit']==32)
    after=[s for s in ep if s['tick_ms']>=stop]
    t=np.array([s['tick_ms']-stop for s in after])*.001
    assert np.allclose(np.diff(t),.002)
    return t,np.array([s['omega_rad_s'][1] for s in after]),np.array([s['feedback_drive_a'] for s in after])
def design(t,f,z):
    decay=np.exp(-t*z); phase=2*np.pi*f*t
    return np.stack((np.ones_like(t),t,decay*np.cos(phase),decay*np.sin(phase)),1)
def fit(t,y,mask,f,z):
    A=design(t,f,z);w=np.linalg.lstsq(A[mask],y[mask],rcond=None)[0]
    return w,A@w
def compare():
    t,y,_=trace(FIT);tc,yc,_=trace(CHECK)
    mask=t<.144
    best=(np.inf,None,None)
    for freq in np.arange(5,90,.25):
        for damp in (0,3,6,9,12,15,20,25,30,40):
            _,pred=fit(t,y,mask,freq,damp)
            err=np.mean((pred[mask]-y[mask])**2)
            if err<best[0]:best=(err,freq,damp)
    _,f,z=best
    result={'scope':'Descriptive free-response mode, amplitudes and phase estimated from the first 144 ms of each trace. No independent body-angle observation.'}
    for tag in (FIT,CHECK):
        t,y,amps=trace(tag); m=t<.144;_,p=fit(t,y,m,f,z)
        result[tag]=dict(frequency_hz=float(f),decay_per_s=z,fit_ms=144,
            fit_rms=float(np.sqrt(np.mean((p[m]-y[m])**2))),
            future_rms=float(np.sqrt(np.mean((p[~m]-y[~m])**2))),
            future_constant_rms=float(np.sqrt(np.mean((y[~m]-np.mean(y[m]))**2))),
            after_20ms_peak_feedback_amp=np.max(np.abs(amps[t>=.020]),axis=0).tolist())
    (out/'free_response_mode.json').write_text(json.dumps(result,indent=2));print(result)
compare()
