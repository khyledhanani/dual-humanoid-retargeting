"""Bounded double-precision pairwise nearest neighbours, in both directions."""

import numpy as np
import torch
import warp as wp

from ..human.smplx import gender_of, source_frames
from .source import ContactSet, ContextSet, build_contacts


@wp.kernel(enable_backward=False)
def _nearest(
    x: wp.array3d[wp.vec3d],
    order: wp.array3d[wp.int64],
    cells: wp.array3d[wp.int32],
    ends: wp.array3d[wp.int32],
    lower: wp.array2d[wp.vec3d],
    upper: wp.array2d[wp.vec3d],
    radius: wp.float64,
    distance: wp.array3d[wp.float64],
    index: wp.array3d[wp.int64],
):
    t, a, r = wp.tid()
    i = int(order[t, a, r])
    p = x[t, a, r]
    # No point outside the other surface's expanded box can be a neighbour.
    lo_box = lower[t, 1 - a]
    hi_box = upper[t, 1 - a]
    for axis in range(3):
        if p[axis] < lo_box[axis] or p[axis] > hi_box[axis]:
            return
    best = radius * radius
    neighbour = int(x.shape[2])
    # A ball of the search radius intersects only the adjacent cells.
    # Clamping outlying cells at the two edges can only add candidates.
    key = cells[t, a, r]
    ix = key >> 10
    iy = (key >> 5) & 31
    iz = key & 31
    for dx in range(wp.max(0, ix - 1), wp.min(32, ix + 2)):
        for dy in range(wp.max(0, iy - 1), wp.min(32, iy + 2)):
            base = 1024 * dx + 32 * dy
            lo = ends[t, 1 - a, base + wp.max(0, iz - 1)]
            hi = ends[t, 1 - a, base + wp.min(32, iz + 2)]
            for k in range(lo, hi):
                v = p - x[t, 1 - a, k]
                d = wp.dot(v, v)
                if d < best or (d == best and int(order[t, 1 - a, k]) < neighbour):
                    best = d
                    neighbour = int(order[t, 1 - a, k])
    if best < radius * radius:
        distance[t, a, i] = wp.sqrt(best)
        index[t, a, i] = wp.int64(neighbour)


def _host_queries(ready, distance, index):
    ready.synchronize()
    d, i = distance.numpy(), index.numpy()
    yield from zip(d[:, 0], i[:, 0], d[:, 1], i[:, 1])


def cuda_nearest(h, radius, chunk=32):
    """Grid search in both directions. Sort each person and frame independently."""
    wp.init()
    bound = radius + 1e-6
    pending = None
    for start in range(0, len(h), chunk):
        x = torch.as_tensor(h[start : start + chunk], device="cuda")
        lower, upper = torch.aminmax(x, dim=2)
        origin = lower.amin(1, keepdim=True).unsqueeze(2)
        coords = ((x - origin) / bound).clamp_(0, 31).int()
        keys = (coords[..., 0] * 32 + coords[..., 1]) * 32 + coords[..., 2]
        cells, order = keys.sort()
        points = x.gather(2, order[..., None].expand_as(x))
        counts = keys.new_zeros(*x.shape[:2], 32**3 + 1)
        counts.scatter_add_(2, cells.long() + 1, torch.ones_like(cells))
        ends = counts.cumsum(2, dtype=torch.int32)
        dist = x.new_full(keys.shape, torch.inf)
        idx = torch.full_like(order, h.shape[2])
        wp.launch(
            _nearest,
            dim=keys.shape,
            device=str(x.device),
            stream=wp.stream_from_torch(torch.cuda.current_stream()),
            inputs=[
                wp.from_torch(points, dtype=wp.vec3d),
                wp.from_torch(order),
                wp.from_torch(cells),
                wp.from_torch(ends),
                wp.from_torch(lower - bound, dtype=wp.vec3d),
                wp.from_torch(upper + bound, dtype=wp.vec3d),
                bound,
                wp.from_torch(dist),
                wp.from_torch(idx),
            ],
        )
        # The host selects contacts in time order while the next block runs.
        ready = torch.cuda.Event()
        d = torch.empty_like(dist, device="cpu", pin_memory=True).copy_(dist, non_blocking=True)
        i = torch.empty_like(idx, device="cpu", pin_memory=True).copy_(idx, non_blocking=True)
        ready.record()
        if pending is not None:
            yield from _host_queries(*pending)
        pending = ready, d, i
    if pending is not None:
        yield from _host_queries(*pending)


def cuda_surface(body, actor, start, n, faces, bary, pose, scale, floor, rest):
    """Interpolate on device, returning just slots, joints and pose-slot triangles."""
    i0, i1, w = source_frames(start, n, len(actor["trans"]))
    faces = torch.as_tensor(faces, device="cuda")
    coeff = torch.as_tensor(bary, device="cuda")
    ps = torch.as_tensor(pose, device="cuda")
    axes = torch.tensor([0, 2, 1], device="cuda")
    slots, joints, triangles = [], [], []

    def interp(x, a, b, weight):
        y = (x[a] * (1 - weight) + x[b] * weight)[:, :, axes].double()
        y[:, :, 1].neg_()
        y[:, :, 2] -= floor
        return y * scale

    for lo in range(0, n, 128):
        sl = slice(lo, lo + 128)
        need, inverse = np.unique(np.concatenate((i0[sl], i1[sl])), return_inverse=True)
        a, b = torch.as_tensor(inverse, device="cuda").chunk(2)
        weight = torch.as_tensor(w[sl], dtype=torch.float32, device="cuda")[:, None, None]
        v, j = body.lbs(actor["betas"], actor["root_orient"][need], actor["pose_body"][need],
                        actor["pose_lhand"][need], actor["pose_rhand"][need], actor["trans"][need],
                        chunk=256, gender=gender_of(actor), tensors=True, rest=rest)
        tri = interp(v, a, b, weight)[:, faces]
        slots.append((tri * coeff[None, :, :, None]).sum(2))
        triangles.append(tri[:, ps])
        joints.append(interp(j, a, b, weight))
    return torch.cat(slots), torch.cat(joints).cpu().numpy(), torch.cat(triangles)


def cuda_normals(triangles, canonical, normals):
    """Transport normals with the same FP64 operation order as triangle_frames and einsum."""
    def cross(a, b):
        x, y, z = a.unbind(-1)
        u, v, w = b.unbind(-1)
        return torch.stack((y * w - z * v, z * u - x * w, x * v - y * u), -1)

    def unit(a):
        x, y, z = a.square().unbind(-1)
        return a / torch.sqrt(x + y + z)[..., None]

    def dot(a, b):
        # NumPy's length-three einsum reduces its even lanes before the odd one.
        x, y, z = (a * b).unbind(-1)
        return x + z + y

    a, b, c = triangles.unbind(2)
    axis = unit(b - a)
    normal = unit(cross(b - a, c - a))
    frame = torch.stack((axis, cross(normal, axis), normal), -1)
    ref = torch.as_tensor(canonical, device=frame.device)
    rotation = dot(frame[..., None, :], ref[:, None, :, :])
    return dot(rotation, torch.as_tensor(normals, device=frame.device)[:, None, :]).cpu().numpy()


def unique_rings(neighbors):
    """Sorted set of each slot and its one-ring, padded with the slot count."""
    n = len(neighbors)
    ring = np.sort(np.column_stack((np.arange(n), neighbors)))
    ring[:, 1:][ring[:, 1:] == ring[:, :-1]] = -1
    return np.sort(np.where(ring < 0, n, ring), axis=1)


def cuda_context(h, contacts, nn, rings, config):
    """Vectorized host selection from the bounded CUDA queries, retaining source tie order."""
    n, k = h.shape[1], config.context_neighbours
    radius = config.context_radius
    dist = np.concatenate((nn[0], nn[2]))
    dist[contacts.i] = np.inf
    dist[contacts.j + n] = np.inf
    ids = np.flatnonzero(dist <= radius)
    budget = config.context_budget
    if not len(ids) or not budget:
        empty = np.empty(0, np.int64)
        return ContextSet(empty, empty, np.empty((0, k), np.int64), np.empty((0, k)),
                          np.empty(0), np.empty((0, 3)), np.empty(0))
    if len(ids) > 2 * budget:
        # Retain all ties at the cutoff for the stable, actor-first ordering.
        cutoff = np.partition(dist[ids], budget - 1)[budget - 1]
        ids = ids[dist[ids] <= cutoff]
    ids = ids[dist[ids].argsort(kind="stable")[:budget]]
    actor, centre = np.divmod(ids, n)
    ells = dist[ids]
    nearest = np.where(actor, nn[3][centre], nn[1][centre])
    ring = rings[nearest]
    diff = h[1 - actor[:, None], np.minimum(ring, n - 1)] - h[actor, centre][:, None]
    d = np.linalg.norm(diff, axis=2)
    d[(ring == n) | (d > radius)] = np.inf
    order = d.argsort(axis=1, kind="stable")[:, :k]
    ds = np.take_along_axis(d, order, axis=1)
    nbr = np.full((len(ids), k), -1, np.int64)
    nbr[:, :order.shape[1]] = np.where(np.isfinite(ds), np.take_along_axis(ring, order, 1), -1)
    omega = np.zeros(nbr.shape)
    omega[:, :order.shape[1]] = np.exp(-ds**2 / (2 * config.context_sigma**2))
    omega /= omega.sum(axis=1, keepdims=True)
    target = h[actor, centre] - (omega[:, None] @ h[1 - actor[:, None], nbr])[:, 0]
    beta = np.exp(-ells**2 / (2 * radius**2))
    return ContextSet(actor, centre, nbr, omega, beta / beta.sum(), target, ells)


def cuda_contacts(h, region, config, prev, nn):
    """Vectorized hysteresis and region round-robin from the two directed searches."""
    d12, n12, d21, n21 = nn
    n = len(region)
    i, j = np.flatnonzero(d12 <= config.tau_in), np.flatnonzero(d21 <= config.tau_in)
    if not (len(i) or len(j) or prev):
        return ContactSet(i, j, np.empty((0, 3)), np.empty(0), np.empty(0))
    pairs = [i * n + n12[i], n21[j] * n + j]
    distances = [d12[i], d21[j]]
    if prev is not None and len(prev):
        dist = np.linalg.norm(h[0, prev.i] - h[1, prev.j], axis=1)
        keep = dist <= config.tau_out
        pairs.append((prev.i * n + prev.j)[keep])
        distances.append(dist[keep])
    keys, original = np.unique(np.concatenate(pairs), return_index=True)
    ell = np.concatenate(distances)[original]
    i, j = np.divmod(keys, n)
    if len(keys):
        # Keys are sorted by (i, j). Sort each region by distance, then take
        # one member of every region before taking a second from any region.
        groups = region[i].astype(np.int64) * (int(region.max()) + 1) + region[j]
        order = np.lexsort((ell, groups))
        starts = np.flatnonzero(np.r_[True, np.diff(groups[order]) != 0])
        best = ell[order[starts]]
        if len(np.unique(best)) < len(best):
            # The reference breaks exact region ties by insertion order.
            return build_contacts(h, region, config, prev, nn=nn)[0]
        group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(order)]))
        layer = np.arange(len(order)) - starts[group]
        ids = order[np.lexsort((best[group], layer))[:config.contact_budget]]
        i, j, ell = i[ids], j[ids], ell[ids]
    alpha = np.clip((config.tau_out - ell) / (config.tau_out - config.tau_in), 0.1, 1.0)
    return ContactSet(i, j, h[0, i] - h[1, j], alpha / alpha.sum(), ell)
