"""Float64 forward kinematics for the free roots and zero-offset G1 hinge joints."""

import numpy as np
import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _local(
    q: wp.array2d[wp.float64],
    addr: wp.array[int],
    joint: wp.array[int],
    parent: wp.array[int],
    body_pos: wp.array[wp.vec3d],
    body_rot: wp.array[wp.quatd],
    axis: wp.array[wp.vec3d],
    translation: wp.array2d[wp.vec3d],
    rotation: wp.array2d[wp.quatd],
):
    w, b = wp.tid()
    j = joint[b]
    pos = body_pos[b]
    rot = body_rot[b]
    if j >= 0:
        i = addr[j]
        if parent[b] == 0:
            pos = wp.vec3d(q[w, i], q[w, i + 1], q[w, i + 2])
            rot = wp.normalize(wp.quatd(q[w, i + 4], q[w, i + 5], q[w, i + 6], q[w, i + 3]))
        else:
            rot = rot * wp.quat_from_axis_angle(axis[j], q[w, i])
    translation[w, b] = pos
    rotation[w, b] = rot


@wp.kernel(enable_backward=False)
def _world(
    joint: wp.array[int],
    parent: wp.array[int],
    translation: wp.array2d[wp.vec3d],
    rotation: wp.array2d[wp.quatd],
    axis: wp.array[wp.vec3d],
    pos: wp.array2d[wp.vec3d],
    mat: wp.array2d[wp.mat33d],
    anchor: wp.array2d[wp.vec3d],
    direction: wp.array2d[wp.vec3d],
):
    w, b = wp.tid()
    p = wp.vec3d(translation[w, b])
    r = wp.quatd(rotation[w, b])
    i = parent[b]
    while i > 0:
        a = rotation[w, i]
        p = translation[w, i] + wp.quat_rotate(a, p)
        r = a * r
        i = parent[i]
    m = wp.quat_to_matrix(wp.normalize(r))
    pos[w, b] = p
    mat[w, b] = m
    j = joint[b]
    if j >= 0:
        anchor[w, j] = p
        direction[w, j] = m * axis[j]


@wp.kernel(enable_backward=False)
def _geoms(
    body: wp.array[int],
    local: wp.array[wp.vec3d],
    rotation: wp.array[wp.quatd],
    pos: wp.array2d[wp.vec3d],
    mat: wp.array2d[wp.mat33d],
    disabled: wp.array[float],
    geom_pos: wp.array2d[wp.vec3],
    geom_mat: wp.array2d[wp.mat33],
):
    w, g = wp.tid()
    b = body[g]
    p = pos[w, b] + mat[w, b] * local[g]
    if b != 0 and disabled[w] != 0.0:
        p = wp.vec3d(wp.float64(g) * wp.float64(5.0))
    # Only MuJoCo Warp's narrowphase interface needs float32.
    geom_pos[w, g] = wp.vec3(p)
    geom_mat[w, g] = wp.mat33(mat[w, b] * wp.quat_to_matrix(rotation[g]))


class Kinematics:
    def __init__(self, model, data, batch, disabled):
        m = model
        free = m.body_parentid[m.jnt_bodyid] == 0
        if (np.any(m.body_jntnum > 1) or np.any(m.jnt_pos) or np.any(m.jnt_type[free] != 0)
                or np.any(m.jnt_type[~free] != 3) or np.any(m.qpos0[m.jnt_qposadr[~free]])):
            raise ValueError("Expected DualG1 free roots and zero-offset hinge joints")

        def arr(x, dtype):
            return wp.array(np.ascontiguousarray(x), dtype=dtype, device="cuda")

        parent = arr(m.body_parentid, wp.int32)
        joint = arr(np.where(m.body_jntnum, m.body_jntadr, -1), wp.int32)
        axis = arr(m.jnt_axis, wp.vec3d)
        local_p = wp.empty((batch, m.nbody), dtype=wp.vec3d, device="cuda")
        local_q = wp.empty((batch, m.nbody), dtype=wp.quatd, device="cuda")
        self.q = torch.empty((batch, m.nq), dtype=torch.float64, device="cuda")
        self.pos = self.q.new_empty(batch, m.nbody, 3)
        self.mat = self.q.new_empty(batch, m.nbody, 3, 3)
        self.anchor = self.q.new_empty(batch, m.njnt, 3)
        self.axis = torch.empty_like(self.anchor)
        pos, mat = wp.from_torch(self.pos, wp.vec3d), wp.from_torch(self.mat, wp.mat33d)
        self.launches = [
            (_local, (batch, m.nbody), [
                wp.from_torch(self.q), arr(m.jnt_qposadr, wp.int32), joint, parent, arr(m.body_pos, wp.vec3d),
                arr(m.body_quat[:, [1, 2, 3, 0]], wp.quatd), axis, local_p, local_q,
            ]),
            (_world, (batch, m.nbody), [
                joint, parent, local_p, local_q, axis, pos, mat, wp.from_torch(self.anchor, wp.vec3d),
                wp.from_torch(self.axis, wp.vec3d),
            ]),
            (_geoms, (batch, m.ngeom), [
                arr(m.geom_bodyid, wp.int32), arr(m.geom_pos, wp.vec3d), arr(m.geom_quat[:, [1, 2, 3, 0]], wp.quatd),
                pos, mat, wp.from_torch(disabled), data.geom_xpos, data.geom_xmat,
            ]),
        ]

    def bodies(self):
        for kernel, shape, args in self.launches[:-1]:
            wp.launch(kernel, dim=shape, inputs=args, device="cuda")

    def geoms(self):
        kernel, shape, args = self.launches[-1]
        wp.launch(kernel, dim=shape, inputs=args, device="cuda")
