"""Graph-compatible packing of Warp contacts in reference constraint order."""

import mujoco
import numpy as np
import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _collect(
    n: wp.array[int],
    enabled: wp.array[int],
    worlds: wp.array[int],
    geom: wp.array[wp.vec2i],
    dist: wp.array[float],
    key: wp.array2d[int],
    nf: int,
    floor_activation: wp.float64,
    collision_activation: wp.float64,
    counts: wp.array[int],
    table: wp.array2d[int],
):
    i = wp.tid()
    if i < n[0]:
        w = worlds[i]
        pair = geom[i]
        k = key[pair[0], pair[1]]
        cutoff = wp.where(k < nf, floor_activation, collision_activation)
        if enabled[w] != 0 and k >= 0 and wp.float64(dist[i]) < cutoff:
            col = wp.atomic_add(counts, w, 1)
            if col < table.shape[1]:
                table[w, col] = i


@wp.kernel(enable_backward=False)
def _jacobian(
    table: wp.array2d[wp.int64],
    geom: wp.array[wp.vec2i],
    frame: wp.array[wp.mat33],
    point: wp.array[wp.vec3],
    dist: wp.array[float],
    centre: wp.array2d[wp.vec3],
    body: wp.array[wp.int64],
    floor: int,
    mask: wp.array2d[int],
    ang: wp.array2d[wp.vec3d],
    lin: wp.array2d[wp.vec3d],
    jac: wp.array3d[wp.float64],
):
    w, r, j = wp.tid()
    i = int(table[w, r])
    v = wp.float64(0.0)
    if i >= 0:
        pair = geom[i]
        a, b = pair[0], pair[1]
        sign = mask[int(body[b]), j] - mask[int(body[a]), j]
        if sign != 0:
            n = wp.vec3d(frame[i][0])
            if a != floor and b != floor and dist[i] > 0.0:
                if wp.dot(wp.vec3d(centre[w, b] - centre[w, a]), n) < wp.float64(0.0):
                    n = -n
            # A shared ancestor's two contributions cancel at the contact midpoint.
            velocity = lin[w, j] + wp.cross(ang[w, j], wp.vec3d(point[i]))
            v = wp.float64(sign) * wp.dot(n, velocity)
    jac[w, r, j] = v


def packed_rows(f, enabled, ang, lin, mask, width):
    """Return margin - phi, J, raw row counts and ambiguous floor pairs."""
    d, cfg = f.data, f.cfg
    c = d.contact
    nf = sum(f.nfloor)
    counts = f.key.new_zeros(f.batch)
    table = f.key.new_full((f.batch, width), -1)
    arr = wp.from_torch
    stream = wp.get_stream()
    wp.launch(
        _collect, dim=d.naconmax, device="cuda", stream=stream,
        inputs=[
            d.nacon, arr(enabled.int()), c.worldid, c.geom, c.dist, arr(f.key), nf,
            cfg.floor_activation, cfg.collision_activation, arr(counts), arr(table),
        ],
    )
    # Closest witness per pair, including multi-point floor contacts. Never
    # dereference uninitialized contact geometry in an empty world.
    safe = table.clamp_min(0).long()
    geom = f.contacts[1][safe].masked_fill((table < 0).unsqueeze(-1), 0)
    ids = f.key[geom[:, :, 0], geom[:, :, 1]].masked_fill(table < 0, f.npairs)
    phi = f.contacts[2][safe].double().masked_fill(table < 0, torch.inf)
    order = phi.argsort(dim=1, stable=True)
    order = order.gather(1, ids.gather(1, order).argsort(dim=1, stable=True))
    ids, phi, safe = (x.gather(1, order) for x in (ids, phi, safe))
    # Warp emits several contacts per floor mesh in arbitrary order. A stable
    # sort alone cannot identify the same witness when the lowest points tie.
    tied = torch.zeros_like(ids, dtype=torch.bool)
    tied[:, :-1] = (ids[:, :-1] == ids[:, 1:]) & (phi[:, :-1] == phi[:, 1:])
    pad = ids == f.npairs
    pad[:, 1:] |= ids[:, 1:] == ids[:, :-1]
    floor = ids < nf
    rank = torch.where(floor, phi.atan() + (ids >= f.nfloor[0]) * 4.0, ids.double() + 8.0)
    order = rank.masked_fill(pad, torch.inf).argsort(dim=1, stable=True)
    ids, phi, safe, floor, pad = (x.gather(1, order) for x in (ids, phi, safe, floor, pad))
    if cfg.max_floor_rows < max(f.nfloor):
        for lo, hi in ((0, f.nfloor[0]), (f.nfloor[0], nf)):
            group = (ids >= lo) & (ids < hi) & ~pad
            pad |= group & (group.cumsum(1) > cfg.max_floor_rows)
    ties = ids.masked_fill(~(tied.gather(1, order) & floor & ~pad), -1)
    index = safe.masked_fill(pad, -1)
    jac = ang.new_empty(f.batch, width, 70)
    wp.launch(
        _jacobian, dim=jac.shape, device="cuda", stream=stream,
        inputs=[
            arr(index), c.geom, c.frame, c.pos, c.dist, d.geom_xpos, arr(f.body), f.floor_geom,
            arr(mask.view(-1, 70)), arr(ang, wp.vec3d), arr(lin, wp.vec3d), arr(jac),
        ],
    )
    rhs = torch.where(floor, cfg.floor_margin - phi, cfg.collision_margin - phi)
    return rhs.masked_fill(pad, -torch.inf), jac, counts, ties


def resolve_floor_ties(solver, trial, ties, jac):
    """Use the reference floor derivative when Warp has no unique closest point."""
    robot = solver.robot
    m, d = robot.model, robot.data
    geoms = np.concatenate(solver.constraints.geoms)
    points = np.empty(6)
    derivative = np.empty((3, m.nv))
    world, row = (ties >= 0).nonzero(as_tuple=True)
    worlds, local = torch.unique_consecutive(world, return_inverse=True)
    poses = trial[worlds].cpu().numpy()
    pairs = ties[world, row].cpu().numpy()
    rows = np.empty((len(pairs), jac.shape[2]))
    last = -1
    for i, (w, pair) in enumerate(zip(local.tolist(), pairs, strict=True)):
        if w != last:
            robot.forward(poses[w])
            last = w
        g = int(geoms[pair])
        mujoco.mj_geomDistance(m, d, robot.floor_geom, g, np.inf, points)
        mujoco.mj_jac(m, d, derivative, None, points[3:], int(m.geom_bodyid[g]))
        rows[i] = derivative[2, robot.active]
    jac[world, row] = torch.as_tensor(rows, device=jac.device)
    return worlds
