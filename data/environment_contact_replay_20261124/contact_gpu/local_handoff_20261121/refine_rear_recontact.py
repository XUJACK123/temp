from sweep_rear_material import run
if __name__=='__main__':
    todo=[]
    for lift,h in ((.5,0),(1,0),(1.5,0),(1.25,.5),(1.5,1),(1.75,1),(1.75,1.5)):
        for tc,ze in ((.004,.7),(.008,.35)):
            cfg=('split',h,tc,ze,lift)
            for kind in ('feedback','command'):
                name='fine_%s_%s_%d_%d_%s'%(lift,h,int(tc*1000),int(ze*100),kind)
                todo.append((cfg,kind,name))
    run(todo)
