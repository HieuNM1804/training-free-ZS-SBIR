"""Does patch spread control the final fixed reader? Same-source scale only for diagnostics."""
from torch.nn import functional as F
from . import role_writebind as wb, role_bindingdepth as bd
from .radial import torch as t, io, np, freeze


def concentration(l):
    a = l.softmax(-1)
    b = a.mean(1)
    kl = lambda p: (p*(p*p.shape[-1]).log()).sum(-1)
    h = kl(a).mean(1)
    m = kl(b)
    return t.stack([a.square().sum(-1).reciprocal().mean(1),
                    b.square().sum(-1).reciprocal(), h, m, h-m], -1)


def stats(x, z, v, l):
    x, z, v, l = (a.double() for a in (x,z,v,l))
    r = bd.spread(x).log()
    s = l.var(dim=-1,correction=0).log().mean(1)
    w = v.transpose(1,2).flatten(2)
    p = bd.spread(w)
    rel = p / w.square().sum(-1).mean(1)
    vars = t.stack([r, s, s-r, bd.spread(z).log(), p.log(), rel], -1)
    return t.cat((vars,concentration(l)),1)


def collect(reader, domain, paths):
    V, O, _, meta = freeze.cached(domain)
    last = reader.blocks[-1]
    K = io.fixed.filters(reader)
    j = 0
    layer, logits, errors = [], [], []
    for z in wb.image_states(reader, paths):
        y = reader.blocks[-2](z)[1:]
        x = last.ln_1(y).transpose(0,1)
        v = F.linear(x,last.attn.in_proj_weight.chunk(3)[2]).reshape(len(x),49,12,64).transpose(1,2)
        l = F.linear(x,K).transpose(1,2)
        u = F.layer_norm(y,(768,),None,None,last.ln_1.eps).transpose(0,1)
        sl = slice(j,j+len(x))
        errors.append(t.stack([(x-(u*last.ln_1.weight+last.ln_1.bias)).abs().max(),
                               (v-V[sl].cuda()).abs().max(),
                               (l.softmax(-1)-O['attention'][sl].cuda()).abs().max()]))
        layer.append(stats(x,u,v,l).cpu())
        logits.append(l.cpu())
        j += len(x)
        if j%8192 == 0:
            print(domain,j,flush=True)
    e = t.stack(errors).amax(0)
    Y = t.cat(layer)
    print(domain,j,Y.mean(0).numpy(),e.tolist(),flush=True)
    assert j==len(paths) and Y.isfinite().all()
    assert e[0] < 1.e-4 and e[1:].max() == 0
    return Y,t.cat(logits),e.cpu().numpy(),meta['sha256']


def counter(l, q, g):
    # Label-aware, after encoding: coverage only. No descriptor or score produced.
    vals = []
    for left in range(0,len(l),128):
        sl = slice(left,left+128)
        logit = l[sl].cuda().double()
        a = ((g[sl,:2]-q[sl,:2])/2).exp().cuda()
        u = t.stack([concentration(logit*a[:,j,None,None]) for j in (0,1)],1)
        vals.append(u.cpu())
    return t.cat(vals)


@t.inference_mode()
def run():
    reader = wb.setup()
    (q, l, qe, sk), (g, _, ge, ph) = [collect(reader,k,paths)
                                       for k,paths in zip(('sketch','photo'),io.paths())]
    _,lab,s = io.labels()
    alias = counter(l,q,g[s])
    a,raw = bd.summarize(q,g,lab,s)
    y = lab[s]
    counts = s.bincount()[s].double()
    grouped = t.stack([((alias/counts[:,None,None])[y==c]).sum(0)/100 for c in range(25)])
    assert grouped.isfinite().all()
    print('paired',a.mean(1),grouped.mean(0),flush=True)
    np.savez_compressed(io.OUT/'role_readspread.npz',x=q.float().numpy(),e=[qe,ge],
                        a=a, raw=raw, als=grouped.numpy(), sk=sk, ph=ph,
                        ck=io.visual.CHECKPOINT_SHA,gpu=t.cuda.get_device_name(),
                        code=io.sha(__file__),wb=io.sha(wb.__file__),bd=io.sha(bd.__file__),
                        fs=io.sha(freeze.__file__),fixed=io.sha(io.fixed.__file__))


if __name__ == '__main__':
    run()
