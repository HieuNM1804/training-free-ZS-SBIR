"""Exact cosine on piecewise constant fields of frozen patch contributions."""
import sys
import time
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import score, freeze


def fields(role):
    values, old, op, log = freeze.cached(role)
    grid = torch.arange(7, device="cuda", dtype=torch.float32)
    xy = torch.cartesian_prod(grid, grid)
    edge = torch.arange(8, device="cuda", dtype=torch.float32) - .5
    parts, bounds, sizes = [], [], []
    err = 0.
    for lo in range(0, len(values), 128):
        sl = slice(lo, lo+128)
        a = old["attention"][sl].cuda()
        v = values[sl].cuda()
        writes = (a[..., None]*v).transpose(1, 2).flatten(2)
        t = freeze.linear(writes, op)
        orig = F.normalize(t.sum(1), dim=-1)
        err = max(err, float((old["visual"][sl].cuda() - orig).abs().max()))
        # Normalize the Cartesian product of patch amplitudes. The rest
        # of the L2 field normalization is carried by the overlap lengths.
        parts.append(t / torch.linalg.vector_norm(t, dim=(1, 2), keepdim=True))
        m = a.mean(1)
        m = m/m.sum(-1, keepdim=True)
        center = m @ xy
        radius = (m * (xy[None]-center[:,None,:]).square().sum(2)).sum(1).sqrt()
        bounds.append((edge[None,None,:] - center[:,:,None]) / radius[:,None,None])
        sizes.append(radius)
    t, b, r = torch.cat(parts), torch.cat(bounds), torch.cat(sizes)
    assert err < 1e-5 and t.shape == (len(values),49,512)
    assert (r>0).all() and torch.isfinite(b).all() and torch.isfinite(t).all()
    log["max_integral_error"] = err
    print("fields", role, t.shape, err, r.mean().item(), flush=True)
    return (t, b, r), log


def lengths(qb, qr, gb, gr):
    # Each field cell has area 1/r^2. The L2 norm is r times
    # the Frobenius norm of the message table, hence sqrt(r*s) per axis.
    x, y = qb[:,None,:,:,None], gb[None,:,:,None,:]
    low = torch.maximum(x[..., :-1, :], y[..., :-1])
    high = torch.minimum(x[..., 1:, :], y[..., 1:])
    return ((high-low).clamp_min_(0)*(qr[:,None]*gr[None,:]).sqrt()[:,:,None,None,None]).contiguous()


@triton.jit
def _sum_cells(D, A, OUT, G, BLOCK: tl.constexpr):
    pair = tl.program_id(0)
    q = pair // G
    g = pair % G
    p = tl.arange(0, BLOCK)
    i, j = p // 49, p % 49
    ok = p < 2401
    dot = tl.load(D + ((q*49+i)*G+g)*49+j, mask=ok, other=0.)
    row = tl.load(A + pair*98+(i//7)*7+(j//7), mask=ok, other=0.)
    col = tl.load(A + pair*98+49+(i%7)*7+(j%7), mask=ok, other=0.)
    tl.store(OUT+pair, tl.sum(dot*row*col, 0))


def tile(q, g):
    qt, qb, qr = q
    gt, gb, gr = g
    dot = qt.flatten(0,1) @ gt.flatten(0,1).T
    ov = lengths(qb, qr, gb, gr)
    out = torch.empty(len(qt),len(gt),device=qt.device)
    assert dot.is_contiguous() and ov.shape == (len(qt),len(gt),2,7,7)
    _sum_cells[(out.numel(),)](dot,ov,out,len(gt),BLOCK=4096,num_warps=4)
    return out


def part(data, sl, device):
    return tuple(x[sl].to(device).contiguous() for x in data)


def validate(q, g):
    # Independent check of the integral using the actual rectangles in float64.
    def rectangles(f):
        t,b,r = [x.double() for x in f]
        idx = torch.arange(49, device=t.device)
        lo = torch.stack((b[:,0,idx//7],b[:,1,idx%7]),2)
        hi = torch.stack((b[:,0,idx//7+1],b[:,1,idx%7+1]),2)
        area = (hi-lo).prod(-1)
        field = t/area[...,None]
        return lo,hi,field/((field.square().sum(-1)*area).sum(1).sqrt()[:,None,None])
    ql, qh, qf = rectangles(q)
    gl, gh, gf = rectangles(g)
    low = torch.maximum(ql[:,None,:,None,:], gl[None,:,None,:,:])
    high = torch.minimum(qh[:,None,:,None,:], gh[None,:,None,:,:])
    overlap = (high-low).clamp_min(0).prod(-1)
    naive = ((qf[:,None] @ gf.transpose(1,2)[None])*overlap).sum((2,3))
    torch.testing.assert_close(tile(q,g).double(), naive, rtol=0, atol=3e-6)
    torch.testing.assert_close(tile(q,q).diag(), torch.ones(len(qf), device=qf.device),
                               rtol=0, atol=3e-6)
    torch.testing.assert_close(tile(q,g), tile(g,q).T, rtol=0, atol=3e-6)
    print("integral, self and symmetry checks passed", qf.device, flush=True)

@torch.inference_mode()
def main(commit):
    io.setup()
    start = time.monotonic()
    q, qlog = fields("sketch")
    g, glog = fields("photo")
    devices = list(range(torch.cuda.device_count()))
    assert devices
    n = len(g[0])
    pieces = []
    for d in devices:
        with torch.cuda.device(d):
            qd = part(q, slice(None), d)
            gd = part(g, slice(n*d//len(devices), n*(d+1)//len(devices)), d)
            validate(part(qd, slice(2,11),d), part(gd, slice(1,12),d))
            pieces.append((d,qd,gd))
    assert sum(len(t[2][0]) for t in pieces)==n
    print("devices", devices, "setup seconds", time.monotonic()-start, flush=True)

    def scores(sl):
        chunks = []
        for d, qd, gd in pieces:
            with torch.cuda.device(d):
                query = part(qd,sl,d)
                rows = [tile(query, part(gd,slice(i,i+512),d)) for i in range(0,len(gd[0]),512)]
                chunks.append(torch.cat(rows,1))
        return torch.cat([x.cpu() for x in chunks],1)

    score.run("fields", commit, [__file__], scores,
              {"sketch_radius":q[2].cpu().numpy(), "photo_radius":g[2].cpu().numpy(),
               "devices":len(devices)}, [qlog,glog])


if __name__ == "__main__":
    main(sys.argv[1])
