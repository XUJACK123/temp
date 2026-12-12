"""CAD kinematics evaluated with the same signals available to the H723 board."""
import torch

from observer import rotation


class BodyKinematics:
    def __init__(self, env, model):
        self.env = env
        self.links = {}
        for i, body in enumerate(model["bodies"]):
            name = body["name"]
            self.links[name] = (body["parent"], env.tensor(body["pos"]), rotation(env.tensor([body["quat"]]))[0],
                                env.tensor(body["com"]), float(body["mass"]), i-1)
        self.total_mass = sum(x[4] for x in self.links.values())

    def relative_state(self, q, attitude, velocity):
        cosine, sine = q.cos(), q.sin()
        zero, one = torch.zeros_like(q), torch.ones_like(q)
        joint_rotation = torch.stack((cosine, -sine, zero, sine, cosine, zero, zero, zero, one), -1)
        joint_rotation = joint_rotation.reshape(len(q), 6, 3, 3)
        poses = {}
        combined = torch.zeros_like(q[:, :3])
        for name, (parent, offset, local, center, mass, idx) in self.links.items():
            if parent is None:
                basis = rotation(attitude)
                position = torch.zeros_like(combined)
            else:
                parent_basis, parent_position = poses[parent]
                position = parent_position + parent_basis @ offset
                basis = parent_basis @ local @ joint_rotation[:,idx]
            poses[name] = basis, position
            combined += mass * (position + basis @ center)
        center = combined / self.total_mass
        wheel = (poses["right_wheel"][1] + poses["left_wheel"][1]) * .5
        vx = (rotation(attitude) @ velocity[:,:,None])[:,0,0]
        return center, wheel, vx
