"""Sparse FP64 normal equations for SCAR. Only the CUDA backend imports this module.

Each surface residual depends on the ancestors of its endpoints. Tile 16 vector
residuals at a time, build the active columns in shared memory and accumulate
only their triangular products. The gradient is the last row of [J e]' [J e].
Separate tiles keep the summation order fixed without floating point atomics.
"""

import numpy as np
import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _evaluate(
    layout: wp.array[wp.vec4i],
    frame: wp.array[wp.int64],
    enabled: wp.array[wp.int32],
    slot_body: wp.array[wp.int64],
    loc: wp.array[wp.vec3d],
    normals: wp.array[wp.vec3d],
    rot: wp.array2d[wp.mat33d],
    pos: wp.array2d[wp.vec3d],
    pose_ids: wp.array2d[wp.int64],
    pose_w: wp.array2d[wp.float64],
    target: wp.array2d[wp.vec3d],
    ci: wp.array2d[wp.int64],
    ct: wp.array2d[wp.vec4d],
    xi: wp.array2d[wp.int64],
    xt: wp.array2d[wp.float64],
    feet: wp.array[wp.int64],
    foot_weight: wp.array2d[wp.float64],
    anchors: wp.array2d[wp.vec3d],
    points: wp.array2d[wp.vec4d],
    bodies: wp.array2d[wp.int32],
    errors: wp.array2d[wp.vec4d],
    costs: wp.array2d[wp.float64],
):
    w, r = wp.tid()
    spec = layout[r]
    kind, index, start, count = spec[0], spec[1], spec[2], spec[3]
    f = int(frame[w])
    weight = wp.float64(0.0)
    offset = wp.vec3d()
    # A zero weight also masks padding and retired worlds.
    if enabled[w] != 0:
        if kind == 0 or kind == 1:
            offset = target[f, index]
            weight = pose_w[w, index]
        elif kind == 2:
            offset = anchors[w, index]
            weight = foot_weight[f, index]
        elif kind == 3:
            c = ct[f, index]
            offset = wp.vec3d(c[0], c[1], c[2])
            weight = c[3]
        elif kind == 4:
            j = index * (count + 3)
            offset = wp.vec3d(xt[f, j], xt[f, j + 1], xt[f, j + 2])
            weight = xt[f, j + 3]
    e = wp.vec3d()
    if weight != wp.float64(0.0):
        for k in range(count):
            slot = int(0)  # noqa: UP018 - Warp loop variable
            coeff = wp.float64(1.0)
            if kind == 0 or kind == 1:
                slot = int(pose_ids[w, index])
            elif kind == 2:
                slot = int(feet[index])
            elif kind == 3:
                slot = int(ci[f, index * 2 + k])
                if k != 0:
                    coeff = wp.float64(-1.0)
            else:
                slot = int(xi[f, index * count + k])
                if k != 0:
                    coeff = -xt[f, index * (count + 3) + 3 + k]
            b = int(slot_body[slot])
            v = loc[slot]
            if kind == 1:
                v = normals[slot]
            p = rot[w, b] * v
            if kind == 1:
                # Normals rotate but have no translational derivative.
                coeff = wp.float64(0.0)
            else:
                p = coeff * (p + pos[w, b])
            e += p
            points[w, start + k] = wp.vec4d(p[0], p[1], p[2], coeff)
            bodies[w, start + k] = b
        e = weight * (e - offset)
    errors[w, r] = wp.vec4d(e[0], e[1], e[2], weight)
    costs[w, r] = wp.dot(e, e)


# One block per tile. The first two sets of tiles touch only one actor (35
# columns each). Coupled tiles can touch all 70. For each point p with weight
# c, d(c*p) = c*linear + angular x (c*p) on ancestors, zero elsewhere.
_PRODUCTS = r"""
#ifdef __CUDA_ARCH__
constexpr int R=16, T=256, S=72;
int t=threadIdx.x, w=blockIdx.x/tiles, tile=blockIdx.x%tiles;
if (!enabled[w]) return;
int actor=tile/solo;
bool paired=actor>=2;
int n=paired ? 70 : 35, base=paired ? 0 : 35*actor;
int row0=tile*R, off=(w*tiles+tile)*R;
__shared__ double jac[3*R][S];
__shared__ unsigned int used[3];
__shared__ int cols[S], nc;
if(t<3) used[t]=0;
__syncthreads();
for(int i=t;i<R*S;i+=T){
    int r=i/S, j=i%S;
    if(j>n) continue;
    double *err=&errors[4*(off+r)];
    double x=0.,y=0.,z=0.;
    if(j==n){
        x=err[0];y=err[1];z=err[2];
    }else if(err[3]!=0.){
        int a=base+j, p=w*npoints+spec[4*(row0+r)+2];
        int end=p+spec[4*(row0+r)+3];
        double *v=&lin[3*(w*70+a)], *u=&ang[3*(w*70+a)];
        for(;p<end;p++){
            if(!mask[bodies[p]*70+a]) continue;
            double *d=&points[4*p];
            x+=v[0]*d[3]+u[1]*d[2]-u[2]*d[1];
            y+=v[1]*d[3]+u[2]*d[0]-u[0]*d[2];
            z+=v[2]*d[3]+u[0]*d[1]-u[1]*d[0];
        }
        x*=err[3];y*=err[3];z*=err[3];
        if(x!=0. || y!=0. || z!=0.) atomicOr(&used[j>>5],1u<<(j&31));
    }
    jac[3*r][j]=x;jac[3*r+1][j]=y;jac[3*r+2][j]=z;
}
__syncthreads();
if(t<n && ((used[t>>5]>>(t&31))&1u)){
    int k=__popc(used[t>>5]&((1u<<(t&31))-1u));
    if(t>=32) k+=__popc(used[0]);
    if(t>=64) k+=__popc(used[1]);
    cols[k]=t;
}
if(t==0){
    nc=__popc(used[0])+__popc(used[1])+__popc(used[2]);
    cols[nc]=n;
}
__syncthreads();
double *out=paired ? &both[(w*(tiles-2*solo)+tile-2*solo)*2555] :
                     &single[(w*2*solo+tile)*665];
// Triangular column pairs, omitting the bottom right (cost) entry.
for(int k=t;k<nc*(nc+3)/2;k+=T){
    int i=(int)(sqrtf(2.f*k+.25f)-.5f);
    int a=cols[i], b=cols[k-i*(i+1)/2];
    double s=0.;
    #pragma unroll 6
    for(int l=0;l<3*R;l++) s+=jac[l][a]*jac[l][b];
    out[a*(a+1)/2+b]=s;
}
#endif
"""


@wp.func_native(_PRODUCTS)
def _products(
    spec: wp.array[wp.int32],
    mask: wp.array[wp.int32],
    lin: wp.array[wp.float64],
    ang: wp.array[wp.float64],
    points: wp.array[wp.float64],
    bodies: wp.array[wp.int32],
    errors: wp.array[wp.float64],
    enabled: wp.array[wp.int32],
    tiles: int,
    solo: int,
    npoints: int,
    single: wp.array[wp.float64],
    both: wp.array[wp.float64],
): ...


@wp.kernel(enable_backward=False)
def _accumulate(
    spec: wp.array[wp.int32],
    mask: wp.array[wp.int32],
    lin: wp.array[wp.float64],
    ang: wp.array[wp.float64],
    points: wp.array[wp.float64],
    bodies: wp.array[wp.int32],
    errors: wp.array[wp.float64],
    enabled: wp.array[wp.int32],
    tiles: int,
    solo: int,
    npoints: int,
    single: wp.array[wp.float64],
    both: wp.array[wp.float64],
):
    _products(spec, mask, lin, ang, points, bodies, errors, enabled, tiles, solo, npoints, single, both)


def _flat(t):
    return wp.from_torch(t.view(-1))


class Objective:
    """Static slots and workspace for a fixed batch size and target block."""

    def __init__(self, f, targets):
        self.f = f
        self.mask = f.mask.int().flatten()
        self.batch = b = f.batch
        self.cfg = cfg = targets.cfg
        self.eye = targets.eye
        self.data = None
        rows = []
        cursor = 0

        def add(kind, index, count):
            nonlocal cursor
            rows.append((kind, index, cursor, count))
            cursor += count

        # Pad both single-actor groups equally. No tile straddles two actors.
        sizes = [v[0].size(1) for v in targets.pose]
        nf = targets.feet.size(1) // 2
        self.solo = (2 * max(sizes) + nf + 15) // 16
        ids, weights = [], []
        body_order = [f.slot_body[v[0][0]].cpu().numpy().argsort(kind="stable") for v in targets.pose]
        for a, (idx, w, _, _) in enumerate(targets.pose):
            ids.extend([idx, idx])
            weights.extend(w.unbind(1))
            for k in range(2):
                # Nearby rows on the same link share almost all of their active columns.
                for j in body_order[a]:
                    add(k, sum(sizes[:a]) * 2 + k * sizes[a] + j, 1)
            for j in range(nf):
                add(2, a * nf + j, 1)
            while len(rows) < (a + 1) * self.solo * 16:
                add(-1, 0, 0)
        for j in range(cfg.contact_budget):
            add(3, j, 2)
        for j in range(cfg.context_budget):
            add(4, j, cfg.context_neighbours + 1)
        while len(rows) % 16:
            add(-1, 0, 0)
        self.tiles = len(rows) // 16
        self.spec = torch.tensor(rows, device="cuda", dtype=torch.int32)
        self.ids = torch.cat(ids, 1).long()
        self.weights = torch.cat(weights, 1).double()
        self.feet = targets.feet[0].contiguous()
        self.points = self.eye.new_empty(b, cursor, 4)
        self.bodies = self.spec.new_empty(b, cursor)
        self.errors = self.eye.new_empty(b, len(rows), 4)
        self.costs = self.eye.new_empty(b, len(rows))
        # Symmetric unpack of the triangular entries. Cross-actor terms have no single-actor contribution.
        r, c = np.indices((70, 70))
        i, j = np.maximum(r, c), np.minimum(r, c)
        self.both_idx = torch.as_tensor(i * (i + 1) // 2 + j, device="cuda")
        i, j = np.maximum(r % 35, c % 35), np.minimum(r % 35, c % 35)
        local = (r // 35) * 665 + i * (i + 1) // 2 + j
        self.local_idx = torch.as_tensor(np.where(r // 35 == c // 35, local, 1330), device="cuda")
        self.pose_mask = (self.spec[:, 0] < 2).double()
        self.foot_mask = (self.spec[:, 0] == 2).double()

    def bind(self, targets):
        """Pack time and world into a single index for independent frame cursors."""
        t = targets
        pos = torch.cat([v for _, _, p, n in t.pose for v in (p, n)], 2)
        foot = t.foot_weight * t.support[:, :, t.foot_id]
        data = [v.flatten(0, 1) for v in (pos, t.ci, t.ct, t.xi, t.xt, foot)]
        if self.data is None:
            self.data = data
        else:
            # Replays read the original addresses captured on the first block.
            for dest, src in zip(self.data, data, strict=True):
                dest.copy_(src)

    def evaluate(self, frame, enabled, anchors, delta):
        f = self.f
        pos, ci, ct, xi, xt, foot = self.data
        arr = wp.from_torch
        wp.launch(
            _evaluate, dim=self.costs.shape, device="cuda", stream=wp.get_stream(),
            inputs=[
                arr(self.spec, wp.vec4i), arr(frame), arr(enabled.int()), arr(f.slot_body),
                arr(f.local, wp.vec3d), arr(f.normal, wp.vec3d), arr(f.xmat, wp.mat33d), arr(f.xpos, wp.vec3d),
                arr(self.ids), arr(self.weights), arr(pos, wp.vec3d), arr(ci.flatten(1)), arr(ct, wp.vec4d),
                arr(xi.flatten(1)), arr(xt.flatten(1)), arr(self.feet), arr(foot), arr(anchors, wp.vec3d),
                arr(self.points, wp.vec4d), arr(self.bodies), arr(self.errors, wp.vec4d), arr(self.costs),
            ],
        )
        s = self.solo * 32
        c = s + self.cfg.contact_budget
        p = self.costs[:, :s]
        return torch.stack((
            (p * self.pose_mask[:s]).sum(1),
            self.costs[:, s:c].sum(1),
            self.costs[:, c:c + self.cfg.context_budget].sum(1),
            delta.square().sum(1) * (self.cfg.lambda_temporal / self.cfg.dt**2),
            (p * self.foot_mask[:s]).sum(1),
        ), 1)

    def equations(self, ang, lin, delta, temporal, enabled):
        """Return J'J + mu*I and J'e. Temporal rows are diagonal."""
        b, tiles, solo = self.batch, self.tiles, self.solo
        single = self.eye.new_zeros(b, 2, solo, 665)
        both = self.eye.new_zeros(b, tiles - 2 * solo, 2555)
        wp.launch(
            _accumulate, dim=b * tiles * 256, block_dim=256, device="cuda",
            stream=wp.get_stream(),
            inputs=[
                _flat(self.spec), _flat(self.mask), _flat(lin), _flat(ang), _flat(self.points),
                _flat(self.bodies), _flat(self.errors), _flat(enabled.int()), tiles, solo, self.points.size(1),
                _flat(single), _flat(both),
            ],
        )
        local = single.sum(2)
        mixed = both.sum(1)
        padded = torch.cat((local.flatten(1), local.new_zeros(b, 1)), 1)
        H = mixed[:, self.both_idx] + padded[:, self.local_idx]
        g = mixed[:, -70:] + local[:, :, -35:].flatten(1)
        wt = (self.cfg.lambda_temporal / self.cfg.dt**2) * temporal.double()
        return H + (wt + self.cfg.damping)[:, None, None] * self.eye, g + wt[:, None] * delta
