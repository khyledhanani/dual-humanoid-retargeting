"""Conservative GPU screening for the CPU-reported minimum signed distance."""

import mujoco
import numpy as np
import torch
import warp as wp


@wp.func
def _box_gap(delta: wp.vec3d, half: wp.vec3d, other: wp.vec3d, axes: wp.mat33d):
    # Enclose the second box in an axis-aligned box in the first box's frame.
    v = wp.vec3d()
    for i in range(3):
        size = half[i] + wp.dot(wp.abs(axes[i]), other)
        v[i] = wp.max(wp.float64(0.0), wp.abs(delta[i]) - size)
    return wp.length(v)


@wp.kernel(enable_backward=False)
def _bounds(
    centres: wp.array2d[wp.vec3d],
    rotations: wp.array2d[wp.mat33d],
    box: wp.array2d[wp.vec3d],
    radius: wp.array[wp.float64],
    pairs: wp.array[wp.vec2i],
    bounds: wp.array2d[wp.float64],
):
    t, k = wp.tid()
    a, b = pairs[k][0], pairs[k][1]
    d = centres[t, b] - centres[t, a]
    bound = wp.length(d) - radius[a] - radius[b]
    if bound < wp.float64(0.201):
        x, y = rotations[t, a], rotations[t, b]
        delta = d + y * box[b, 0] - x * box[a, 0]
        u, v = wp.transpose(x) * delta, wp.transpose(y) * delta
        p, q = box[a, 1], box[b, 1]
        xy = wp.transpose(x) * y
        bound = wp.max(bound, _box_gap(u, p, q, xy))
        bound = wp.max(bound, _box_gap(v, q, p, wp.transpose(xy)))
        length = wp.length(delta)
        if length > wp.float64(0.0):
            along = length - (wp.dot(wp.abs(u), p) + wp.dot(wp.abs(v), q)) / length
            bound = wp.max(bound, along)
    bounds[t, k] = bound


def robot_distances(robot, poses, width=96, chunk=2048):
    """Recompute MuJoCo gaps, culling pairs with disjoint bounding volumes.

    These bounds are used only for ranking and pruning. For overlap the
    unsigned box gap is zero, so no potential penetration can be pruned.
    If the shortlist runs out, retry the frame on the reference path.
    """
    wp.init()
    m, d = robot.model, robot.data
    pairs = [(int(a), int(b)) for a in robot.geoms[0] for b in robot.geoms[1]]
    stream = wp.stream_from_torch(torch.cuda.current_stream())

    def array(data, dtype):
        return wp.from_torch(torch.as_tensor(data, device="cuda"), dtype=dtype)

    table = array(np.array(pairs, np.int32), wp.vec2i)
    box = array(m.geom_aabb.reshape(-1, 2, 3), wp.vec3d)
    radius = array(m.geom_rbound, wp.float64)
    result = np.full(len(poses), 0.2)
    for start in range(0, len(poses), chunk):
        block = poses[start:start + chunk]
        pos = np.empty((len(block), m.ngeom, 3))
        rot = np.empty((len(block), m.ngeom, 3, 3))
        for t, q in enumerate(block):
            robot.forward(q)
            pos[t] = d.geom_xpos
            rot[t] = d.geom_xmat.reshape(-1, 3, 3)

        bounds = torch.empty((len(block), len(pairs)), dtype=torch.float64, device="cuda")
        wp.launch(
            _bounds, dim=bounds.shape, device="cuda", stream=stream,
            inputs=[array(pos, wp.vec3d), array(rot, wp.mat33d), box, radius, table, wp.from_torch(bounds)],
        )
        values, indices = bounds.topk(min(width, len(pairs)), largest=False)
        for t, (gaps, ids) in enumerate(zip(values.cpu().numpy(), indices.cpu().numpy(), strict=True)):
            best = 0.2
            if gaps[0] > best + 1e-6:
                continue
            robot.forward(block[t])
            for gap, index in zip(gaps, ids, strict=True):
                if gap > max(best, 0.0) + 1e-6:
                    break
                a, b = pairs[index]
                best = min(best, mujoco.mj_geomDistance(m, d, a, b, 0.2, robot._fromto))
            else:
                best = robot.min_robot_distance()
            result[start + t] = best
    return result
