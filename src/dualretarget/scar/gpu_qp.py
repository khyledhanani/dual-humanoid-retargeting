"""Double precision active-set SCAR QPs, one CUDA block per world.

Use the dual of A x >= b. Eliminating xi adds 1/slack_weight to the soft
diagonal of A H^-1 A' (the optimal slack is lambda_soft / slack_weight).
The working set stores its inverse W, U = H^-1 A' W and the projected
inverse D = H^-1 - U A H^-1. Bordering or deleting a row is a rank-one
update. Singular pivots, cycling, capacity and KKT failures go to Clarabel.
"""

import numpy as np
import torch
import warp as wp

from ..qp import solve_qp

# Shared memory holds the dense projected inverse. U and W use global scratch.
# Rows in order are lower, upper, soft and protected. A very negative RHS
# disables padding and unprotected rows.
_ACTIVE = r"""
#ifdef __CUDA_ARCH__
constexpr int N=70, M=96, T=256;
__shared__ double D[N*N], x[N], u[N], v[M], lam[M], tmp[T];
__shared__ int ids[M], choice[T];
int t=threadIdx.x, w=blockIdx.x;
if (!active[w]) return;
double *U=&work[w*(N+M)*M], *W=U+N*M;
// Only store the geometry rows. The two bound blocks are signed unit
// vectors, and the protected rows use the same J as the soft constraints.
int ng=(nr-2*N)/2;
double *H=&h[w*N*N], *G=&g[w*N], *B=&rhs[w*nr], *J=a+w*ng*N;
for(int i=t;i<N*N;i+=T) D[i]=H[i];
__syncthreads();
// Symmetric sweep (Gauss-Jordan on a positive definite matrix).
for(int k=0;k<N;k++){
    if(t<N) u[t]=D[t*N+k];
    __syncthreads();
    double inv=1.0/u[k];
    for(int i=t;i<N*N;i+=T){
        int r=i/N,c=i%N;
        D[i]=r==k ? (c==k ? -inv : u[c]*inv) :
             c==k ? u[r]*inv : D[i]-u[r]*u[c]*inv;
    }
    __syncthreads();
}
for(int i=t;i<N*N;i+=T) D[i]=-D[i];
__syncthreads();
if(t<N){
    double s=0;
    for(int j=0;j<N;j++) s-=D[t*N+j]*G[j];
    x[t]=s;
}
__syncthreads();
int m=0;
for(int it=0;it<240;it++){
    // Remove a dual-infeasible row, otherwise add the most violated row.
    double best=1.e-10;
    int idx=-1;
    if(t<m && lam[t]<-1.e-10){best=1.e10-lam[t]; idx=nr+t;}
    for(int i=t;i<nr;i+=T){
        if(B[i]<-1.e20) continue;
        double b=B[i];
        if(i<N) b-=x[i];
        else if(i<2*N) b+=x[i-N];
        else {
            int r=i-2*N;
            if(r>=ng) r-=ng;
            for(int j=0;j<N;j++) b-=J[r*N+j]*x[j];
        }
        if(b>best){
            bool used=false;
            for(int j=0;j<m;j++) used |= ids[j]==i;
            if(!used){best=b;idx=i;}
        }
    }
    tmp[t]=best; choice[t]=idx;
    __syncthreads();
    for(int k=T/2;k;k/=2){
        if(t<k && tmp[t+k]>tmp[t]){ tmp[t]=tmp[t+k];choice[t]=choice[t+k]; }
        __syncthreads();
    }
    int row=choice[0];
    double err=tmp[0];
    __syncthreads();
    if(row<0){
        if(t<N) result[w*N+t]=x[t];
        if(t<m) dual[w*nr+ids[t]]=lam[t];
        if(t==0) done[w]=1;
        return;
    }
    bool add=row<nr;
    int l=add ? m : row-nr;
    if(add && m==M) return;
    if(add && row<2*N){
        int j=row<N ? row : row-N;
        double sign=row<N ? 1. : -1.;
        if(t<N) u[t]=sign*D[t*N+j];
        if(t<m) v[t]=sign*U[j*M+t];
        if(t==0) tmp[0]=D[j*N+j];
    }else if(add){
        int r=row-2*N;
        if(r>=ng) r-=ng;
        if(t<N){
            double s=0;
            for(int j=0;j<N;j++) s+=D[t*N+j]*J[r*N+j];
            u[t]=s;
        }
        if(t<m){
            double s=0;
            for(int j=0;j<N;j++) s+=U[j*M+t]*J[r*N+j];
            v[t]=s;
        }
        __syncthreads();
        if(t==0){
            double s=(row<2*N+ng) ? reg : 0.;
            for(int j=0;j<N;j++) s+=u[j]*J[r*N+j];
            tmp[0]=s;
        }
    }else{
        if(t<N) u[t]=U[t*M+l];
        if(t<m) v[t]=-W[t*M+l];
        if(t==0){tmp[0]=W[l*M+l];tmp[1]=lam[l];}
    }
    __syncthreads();
    if(!(tmp[0]>1.e-14)) return;
    double scale=(add ? 1. : -1.)/tmp[0];
    double delta=scale*(add ? err : tmp[1]);
    if(t<N) x[t]+=u[t]*delta;
    if(t<m) lam[t]-=v[t]*delta;
    for(int i=t;i<N*N;i+=T) D[i]-=scale*u[i/N]*u[i%N];
    for(int i=t;i<N*m;i+=T) U[(i/m)*M+i%m]-=scale*u[i/m]*v[i%m];
    for(int i=t;i<m*m;i+=T) W[(i/m)*M+i%m]+=scale*v[i/m]*v[i%m];
    __syncthreads();
    if(add){
        if(t<N) U[t*M+m]=scale*u[t];
        if(t<m) W[t*M+m]=W[m*M+t]=-scale*v[t];
        if(t==0){ W[m*M+m]=scale; ids[m]=row; lam[m]=delta; }
        ++m;
    }else{
        --m;
        if(t<N) U[t*M+l]=U[t*M+m];
        if(t<m && t!=l) W[t*M+l]=W[l*M+t]=W[t*M+m];
        if(t==0){ W[l*M+l]=W[m*M+m]; ids[l]=ids[m]; lam[l]=lam[m]; }
    }
    __syncthreads();
}
#endif
"""


@wp.func_native(_ACTIVE)
def _active(
    h: wp.array[wp.float64],
    g: wp.array[wp.float64],
    a: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    nr: int,
    reg: wp.float64,
    active: wp.array[wp.int32],
    work: wp.array[wp.float64],
    result: wp.array[wp.float64],
    dual: wp.array[wp.float64],
    done: wp.array[wp.int32],
): ...


@wp.kernel(enable_backward=False)
def _solve(
    h: wp.array[wp.float64],
    g: wp.array[wp.float64],
    a: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    nr: int,
    reg: wp.float64,
    active: wp.array[wp.int32],
    work: wp.array[wp.float64],
    result: wp.array[wp.float64],
    dual: wp.array[wp.float64],
    done: wp.array[wp.int32],
):
    _active(h, g, a, rhs, nr, reg, active, work, result, dual, done)


def _fallback(H, g, lb, ub, J, b, protect, weight, tol):
    k = len(b)
    P = np.eye(70 + k) * weight
    P[:70, :70] = H
    I = np.eye(70 + k)
    rows = np.vstack(
        (I[:70], -I[:70], -I[70:], np.c_[-J, -np.eye(k)], np.c_[-J[protect], np.zeros((protect.sum(), k))])
    )
    x = solve_qp(P, np.r_[g, np.zeros(k)], rows, np.r_[ub, -lb, np.zeros(k), -b, tol - b[protect]])
    return None if x is None else x[:70].clip(lb, ub)


def solve_batch(H, g, lb, ub, J, b, protect, active, weight, tol, *, defer=False):
    """Solve J dq + slack >= b with optional hard envelope. Padding has b = -inf."""
    wp.init()
    n, k = b.shape
    rhs = torch.cat((lb, -ub, b, torch.where(protect, b - tol, -torch.inf)), 1)
    x, dual = torch.zeros_like(g), torch.zeros_like(rhs)
    done = torch.zeros_like(active, dtype=torch.int32)
    work = g.new_empty(n, 166 * 96)

    def flat(t):
        return wp.from_torch(t.contiguous().view(-1))

    wp.launch(
        _solve,
        dim=n * 256,
        block_dim=256,
        device=str(H.device),
        stream=wp.get_stream() if defer else wp.stream_from_torch(torch.cuda.current_stream()),
        inputs=[
            flat(H),
            flat(g),
            flat(J),
            flat(rhs),
            rhs.size(1),
            1 / weight,
            flat(active.int()),
            flat(work),
            flat(x),
            flat(dual),
            flat(done),
        ],
    )
    # Check the original primal, dual and complementarity conditions independently.
    lower, upper, soft, hard = dual.split((70, 70, k, k), dim=1)
    motion = (J @ x.unsqueeze(-1)).squeeze(-1)
    gap = torch.cat((x, -x, motion, motion), 1) - rhs
    gap[:, 140 : 140 + k] += soft / weight
    gap = torch.where(rhs.isneginf(), 0.0, gap)
    force = (J.mT @ (soft + hard).unsqueeze(-1)).squeeze(-1)
    grad = (H @ x.unsqueeze(-1)).squeeze(-1) - (lower - upper + force) + g
    residual = torch.stack((-gap.amin(1), -dual.amin(1), (gap * dual).abs().amax(1), grad.abs().amax(1))).amax(0)
    fallback = active & ~((done != 0) & (residual <= 1e-7))
    failed = torch.zeros_like(active)
    if not defer:
        recover(x, failed, fallback, H, g, lb, ub, J, b, protect, weight, tol)
    return x.clamp(lb, ub), failed, fallback, residual


def recover(x, failed, fallback, H, g, lb, ub, J, b, protect, weight, tol):
    """Run the reference solver only for failed worlds, outside graph capture."""
    for i in fallback.nonzero().flatten().tolist():
        valid = b[i].isfinite()
        data = (H[i], g[i], lb[i], ub[i], J[i, valid], b[i, valid], protect[i, valid])
        step = _fallback(*(v.cpu().numpy() for v in data), weight, tol)
        if step is None:
            failed[i] = True
        else:
            x[i] = torch.as_tensor(step, device=x.device)
