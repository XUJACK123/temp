"""Read vertical support impulses without changing the Warp controller or plant."""

import torch
import warp as wp


@wp.kernel
def add_support_forces(
    geom: wp.array(dtype=wp.vec2i), frame: wp.array(dtype=wp.mat33),
    world_id: wp.array(dtype=int), address: wp.array2d(dtype=int),
    force: wp.array2d(dtype=float), count: wp.array(dtype=int),
    group: wp.array(dtype=int), floor: int, sum_force: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i >= count[0]:
        return
    pair = geom[i]
    first = pair[0] == floor
    if not first and pair[1] != floor:
        return
    other = pair[1] if first else pair[0]
    row = address[i, 0]
    world = world_id[i]
    if other < 0 or other >= group.shape[0] or row < 0 or row >= force.shape[1]:
        return
    if world < 0 or world >= sum_force.shape[0]:
        return
    slot = group[other]
    if slot >= 0:
        z = frame[i][0, 2] * (1. if first else -1.)
        wp.atomic_add(sum_force, world, slot, z * wp.max(force[world, row], 0.))


class ContactImpulse:
    def __init__(self, env, *, trace=False):
        self.env = env
        self.trace = trace
        self.graph_compatible = type(self) is ContactImpulse and not trace
        self.total = env.qpos.new_zeros((env.num_envs, 3))
        self.average = self.total.clone()
        self.trace_load = []
        self.trace_balance = []
        self.constraint = wp.to_torch(env.data.qfrc_constraint) if trace else None
        if not trace:
            if int(env.mj.opt.cone) != 1:
                raise ValueError("The Warp impulse accumulator requires elliptic contact forces")
            groups = [-1] * env.mj.ngeom
            bodies = [int(body) for body in env.wheel_contacts] + [int(env.belly_contact)]
            for geom_id, body in enumerate(env.mj.geom_bodyid):
                if int(body) in bodies:
                    groups[geom_id] = bodies.index(int(body))
            data = env.data
            self.params = (data.contact.geom, data.contact.frame, data.contact.worldid, data.contact.efc_address,
                           data.efc.force, data.nacon, wp.array(groups, dtype=int, device=env.stream.device),
                           env.contacts.floor, wp.from_torch(self.total))

    def read(self):
        env = self.env
        forces = env.contacts.data.net_forces_w[:, :, 2]
        return torch.column_stack((forces[:, env.wheel_contacts], forces[:, env.belly_contact])) / env.weight

    def accumulate(self):
        env = self.env
        wp.launch(add_support_forces, dim=env.data.contact.geom.size, inputs=self.params, stream=env.stream)

    def finish_interval(self):
        self.average.copy_(self.total / (20. * self.env.weight))

    def __call__(self, index):
        env = self.env
        if index == 0:
            self.total.zero_()
            self.trace_load.clear()
            self.trace_balance.clear()
        if self.trace:
            env.contacts.update()
            loads = self.read()
            self.total.add_(loads)
            summed = env.contacts.data.net_forces_w[..., 2].sum(1) / env.weight
            self.trace_balance.append(torch.column_stack((summed, self.constraint[:, 2] / env.weight)))
            self.trace_load.append(loads)
            self.average.copy_(self.total / (index + 1))
        else:
            self.accumulate()
            if index == 19:
                self.finish_interval()
