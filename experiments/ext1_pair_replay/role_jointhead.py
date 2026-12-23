"""Second moment of jointly sampled attention. Closed form, no sampled image features."""
import numpy as np
import torch
from torch.nn.functional import normalize


def joint(a, b):
    """P(argmin E_i/a_i=i, argmin E_j/b_j=j) for shared unit exponentials."""
    ratio = a / b
    r, idx = ratio.sort(-1)
    ar, br = a.gather(-1, idx), b.gather(-1, idx)
    den = (ar.flip(-1).cumsum(-1).flip(-1) - ar) + r * br.cumsum(-1)
    step = r.diff(dim=-1) / (den[..., :-1] * den[..., 1:])
    curve = torch.cat([torch.zeros_like(r[..., :1]), step.cumsum(-1)], -1)
    F = torch.empty_like(r).scatter_(-1, idx, curve)
    same = torch.empty_like(r).scatter_(-1, idx, ar / den)
    off = (F.unsqueeze(-1) - F.unsqueeze(-2)).clamp_min_(0.)
    off *= a.unsqueeze(-1)
    off *= b.unsqueeze(-2)
    off.diagonal(dim1=-2, dim2=-1).copy_(same)
    return off


def moment(v, a, coupled, check=False):
    """v has shape batch x head x address x output. a sums to one per head."""
    batch, heads, size = a.shape
    avg = (a.unsqueeze(-2) @ v)
    center = v - avg
    mu = avg.sum(1)
    result = mu.mT @ mu
    if not coupled:
        flat = (a.sqrt().unsqueeze(-1) * center).flatten(1, 2)
        return result + flat.mT @ flat, None
    h, k = torch.triu_indices(heads, heads, 1, device=a.device)
    b = joint(a[:, h], a[:, k])
    err = torch.maximum((b.sum(-1) - a[:, h]).abs().amax(),
                        (b.sum(-2) - a[:, k]).abs().amax())
    if check:
        assert b.min() >= 0 and err < 1.e-9
    P = a.new_zeros(batch, heads, size, heads, size)
    idx = torch.arange(heads, device=a.device)
    P[:,h,:,k,:] = b.transpose(0,1)
    P[:,k,:,h,:] = b.mT.transpose(0,1)
    P[:,idx,:,idx,:] = a.diag_embed().transpose(0,1)
    P = P.reshape(batch, heads*size, heads*size)
    c = center.flatten(1,2)
    out = result + c.mT @ (P @ c)
    if check:
        d = v.flatten(1,2)
        torch.testing.assert_close(out, d.mT @ (P @ d), rtol=1.e-8, atol=1.e-9)
    return out, err


def variability(v, a):
    """Energy of address variability for real vs spatially constant values."""
    ave = a.unsqueeze(-2) @ v
    m = (a[..., None] * v).sum(1)
    d = m.norm(dim=-1)
    p = d / d.sum(1, keepdim=True)
    ref = ave.sum(1)
    def spread(t):
        x = t / p[...,None] - ref
        return (p*x.square().sum(2)).sum(1)
    const = (a[..., None]*ave).sum(1)
    return torch.stack([spread(m), spread(const), ref.square().sum((1,2))], 1)


def stream(role, data, ij, sc, coupled, stats, errors):
    from .radial import freeze, signed_root
    val, obs, op, meta = data
    op = {k:x.double() for k,x in op.items()}
    W = freeze.linear(torch.eye(768, device='cuda', dtype=torch.double), op)
    W = W.reshape(12,64,512)
    block_errors = []
    for l in range(0,len(val),32):
        sl = slice(l,l+32)
        a = obs['attention'][sl].cuda().double()
        a = a / a.sum(2,keepdim=True)
        v = val[sl].cuda().double() @ W
        if coupled:
            stats[role].append(variability(v,a).cpu())
        m, err = moment(v, a, coupled, l == 0)
        if coupled:
            block_errors.append(err)
        if l == 0:
            q = (a.unsqueeze(-2) @ v).sum(1).squeeze(1)
            torch.testing.assert_close(normalize(q), obs['visual'][sl].cuda().double(),
                                       atol=2e-6, rtol=1e-5)
            same, _ = moment(v[:1], a[:1], coupled)
            torch.testing.assert_close(m[:1], same, atol=1e-10,rtol=1e-9)
        z = normalize(signed_root(m[:,ij[0],ij[1]])*sc).float()
        yield l, z
    if coupled:
        errors.append(torch.stack(block_errors).max().item())


@torch.inference_mode()
def run():
    from .radial import io, freeze, metric
    from . import role_secant as se
    io.setup()
    torch.set_num_threads(3)
    q, g = [freeze.cached(k) for k in ('sketch','photo')]
    ij = torch.triu_indices(512,512,device='cuda')
    sc = (1+(ij[0]!=ij[1]).double()).sqrt()
    gallery = torch.empty((17100,len(sc)),device='cuda')
    stats = {'q':[], 'g':[]}
    errors, rows, extra = [], [], []
    for coupled in [True, False]:
        for i,z in stream('g', g, ij, sc, coupled, stats, errors):
            gallery[i:i+len(z)] = z
        assert i+len(z) == 17100
        print('gallery',coupled,errors,flush=True)
        scores = torch.empty(14179,17100)
        for i,z in stream('q', q, ij, sc, coupled, stats, errors):
            scores[i:i+len(z)] = (z @ gallery.T).cpu()
        assert i+len(z)==len(scores) and scores.abs().max()<=1
        rows.append(se.assess(scores,str(coupled)))
        _, labels, src = io.labels()
        y = labels[src].long()
        vals = []
        for i in range(0,len(y),64):
            s = slice(i,i+64)
            u = metric.evaluate.batched_metrics(scores[s],y[s],labels,200,200)
            ref = metric.metrics.evaluate_batch([(scores[s][-1],y[s][-1])],labels,200,200)
            assert (u[-1]-ref[0]).abs().max() < 1e-6
            vals.append(u.double())
        extra.append(torch.zeros(25,2,dtype=torch.double).index_add_(0,y,torch.cat(vals)).numpy())
        del scores
    assert max(errors)<1e-8
    summaries = []
    for key in ['q','g']:
        x = torch.cat(stats[key]).numpy()
        assert (x>0).all() and np.isfinite(x).all()
        summaries.append(np.quantile(np.stack([x[:,0]/x[:,2], x[:,1]/x[:,2], x[:,1]/x[:,0]]),[.1,.5,.9],axis=1))
    np.savez_compressed(io.OUT/'role_jointhead.npz', a=rows, extra=extra, errors=errors,
                        stats=summaries, sk=q[-1]['sha256'], ph=g[-1]['sha256'],
                        gpu=torch.cuda.get_device_name(), code=io.sha(__file__),
                        ck=io.visual.CHECKPOINT_SHA, sec=io.sha(se.__file__), ev=io.sha(metric.evaluate.__file__))


if __name__=='__main__':
    run()
