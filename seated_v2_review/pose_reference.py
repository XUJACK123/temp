"""H723-observable progress along a feasible two-wheel stance path."""
import json

import torch

from full_env import HERE


def estimated_height(guard,quaternion,q):
    from observer import rotation

    up=rotation(quaternion)[:,2]
    heights=[]
    for first in (0,3):
        axis=up
        h=torch.zeros_like(q[:,0])
        for i in range(first,first+3):
            h=h+(axis*guard.offset[i]).sum(1)
            if i<first+2:
                a,b,c=(axis@guard.rotation[i]).unbind(1)
                co,si=q[:,i].cos(),q[:,i].sin()
                axis=torch.stack((a*co+b*si,-a*si+b*co,c),1)
        heights.append(h)
    return guard.radius+(up@guard.belly.T).amin(1)-torch.minimum(*heights)


class PoseReference:
    def __init__(self,env,guard,final_pose):
        self.env=env
        self.guard=guard
        rows=json.loads((HERE/'results/support_path.json').read_bytes())
        if any(not r['valid'] for r in rows):
            raise ValueError('Only calibrated valid support poses may be used for imitation')
        rows=sorted(rows,key=lambda r:r['target_m'])
        coordinates=env.tensor([r['qpos'][7:] for r in rows])
        static=env.tensor([r['motor_nm'] for r in rows])
        static[:,[1,4]]*=.96
        self.height=env.tensor([r['target_m'] for r in rows])
        self.span=(rows[0]['target_m'],rows[-1]['target_m'])
        self.pose=env.plant.encoder_positions(coordinates,static)
        self.pose[-1]=final_pose
        self.progress=torch.zeros_like(env.age,dtype=torch.float32)

    def reset(self,ids,q):
        z=estimated_height(self.guard,self.env.robot.root_quat_w[ids],q[ids])
        self.progress[ids]=z.clamp(*self.span)

    def advance(self,q,start,age):
        from observer import wrap

        z=estimated_height(self.guard,self.env.robot.root_quat_w,q)+.012
        # Let the reference stay slightly ahead of the measured stance, with
        # a bounded step through the geometry when the body rises abruptly.
        reached=z.clamp(*self.span)
        self.progress.add_((reached-self.progress).clamp(0.,.002))
        i=torch.searchsorted(self.height,self.progress).clamp(1,len(self.height)-1)
        t=((self.progress-self.height[i-1])/(self.height[i]-self.height[i-1])).clamp(0,1)
        target=self.pose[i-1]+wrap(self.pose[i]-self.pose[i-1])*t[:,None]
        s=(age.float()/50.).clamp(0,1)
        blend=s.square()*(3-2*s)
        return start+wrap(target-start)*blend[:,None]
