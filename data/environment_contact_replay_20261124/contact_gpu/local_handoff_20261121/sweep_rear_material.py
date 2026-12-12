"""Rear contact timing and chassis rebound sensitivity under recorded hardware input."""
from calibrate_rear_recontact import *
import sys
def one(arg):
    cfg,kind,name=arg
    torch.set_num_threads(1)
    r=replay(cfg,kind,name)
    return name,r
def jobs():
    for kind in ('feedback','command'):
        for style in ('flat','curved'):
            yield ((style,0,.008,1),kind,style+'_'+kind)
    for lift in (0,2,5,10):
        for tc,zeta in ((.008,1),(.004,.7),(.008,.35),(.016,.5)):
            for h in (0,2):
                cfg=('split',h,tc,zeta,lift)
                yield cfg,'feedback','split_%d_%d_%d_%d'%(lift,h,int(tc*1000),int(100*zeta))
def run(todo):
    with ProcessPoolExecutor(max_workers=4) as ex:
        for name,r in ex.map(one,todo):
            (ROOT/(name+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False))
            print(name,r['swing'],r['events']['5.0']['rear'][:1],flush=True)
if __name__=='__main__':
    todo=list(jobs())
    if len(sys.argv)>1:
        todo=[(tuple(read(ROOT/(name+'.json'))['cfg']),'command',name+'_command') for name in sys.argv[1:]]
    run(todo)
