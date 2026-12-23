"""Pool attention-induced value contrasts by directed patch pair. No score adjustment."""
from pathlib import Path
from .radial import torch as t, np, io, freeze, normalize, metric, signed_root, radial
from . import role_reindex as re, radial as rd


def transfer(a, kind):
    n = a.shape[-1]
    if kind == 'independent':
        return a.unsqueeze(-1).expand(*a.shape,n)/n
    assert kind == 'maximal'
    b = (a-1/n).clamp_min(0.)
    c = (1/n-a).clamp_min(0.)
    mass = b.sum(-1,keepdim=True)
    return (b/t.where(mass>0,mass,1.)).unsqueeze(-1)*c.unsqueeze(-2)


def messages(v, a, op, kind):
    a = a/a.sum(-1,keepdim=True)
    w = transfer(a,kind)
    # Flatten the head and channel indices in the same order as CLIP's output projection.
    u = (v.unsqueeze(3)-v.unsqueeze(2))*w.unsqueeze(-1)
    z = freeze.linear(u.permute(0,2,3,1,4).flatten(3).flatten(1,2),op)
    total = freeze.linear((a.unsqueeze(-2)@v).squeeze(2).flatten(1)-v.mean(2).flatten(1),op)
    return z, total, w.sum((2,3)).mean(1)


def extract(v, a, op, ij, sc, kind):
    z, total, mass = messages(v,a,op,kind)
    m = radial(z)
    f = normalize(signed_root(m[:,ij[0],ij[1]])*sc)
    err = ((z.sum(1)-total).norm(dim=-1)/total.norm(dim=-1).clamp_min(1.e-12)).amax()
    normerr = (f.norm(dim=-1)-1).abs().amax()
    return f, t.stack([err,normerr]), mass


def encode(data, ij, sc, kind, errors, stats):
    V,O,op,_ = data
    es, delta, ms = [], [], []
    for i in range(0,len(V),16):
        sl = slice(i,i+16)
        a = O['attention'][sl].cuda()
        v = V[sl].cuda()
        f, err, mass = extract(v,a,op,ij,sc,kind)
        if i == 0:
            op64 = {k:x.double() for k,x in op.items()}
            u, e, _ = extract(v[:2].double(),a[:2].double(),op64,ij,sc.double(),kind)
            single, _, _ = extract(v[:1],a[:1],op,ij,sc,kind)
            delta = t.stack([e.max(),(f[:2]-u).norm(dim=1).max(),(f[:1]-single).norm()])
            print(kind, 'first',delta.tolist(),err.tolist(),flush=True)
            assert delta[0]<1.e-10 and delta[1:].max()<1.e-4
        es.append(err)
        ms.append(mass)
        if i and i%4096==0:
            print(kind,i,t.stack(es).amax(0).tolist(),flush=True)
        yield i,f
    assert i+len(f)==len(V)
    e = t.stack(es).amax(0)
    assert e.max()<1.e-4,e
    errors.append(t.cat([e.double(),delta]).cpu().numpy())
    stats.append(t.cat(ms).double().mean().item())


@t.inference_mode()
def run(path=__file__, kind='maximal'):
    io.setup()
    t.set_num_threads(2)
    q,g = [freeze.cached(k) for k in ['sketch','photo']]
    ij = t.triu_indices(512,512,device='cuda')
    scale = (1+(ij[0]!=ij[1]).float()).sqrt()
    bank = t.empty(17100,len(scale),device='cuda')
    errors, stats = [],[]
    for i, z in encode(g,ij,scale,kind,errors,stats):
        bank[i:i+len(z)] = z
    assert i+len(z)==17100
    print(kind,'gallery',errors,stats,flush=True)
    _,lab,src = io.labels()
    y = lab[src]
    def batches():
        for offset,z in encode(q,ij,scale,kind,errors,stats):
            yield offset,(z@bank.T).cpu()
    sums,err = re.assess(batches(),src,lab,y)
    print(kind,sums.sum(0)/np.array([14179,14179,2500,14179,14179]),errors,stats,flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),sums=sums,n=y.bincount().numpy(),
                        errs=errors,ev=io.sha(metric.evaluate.__file__),err=err,mass=stats,
                        code=io.sha(path),body=io.sha(__file__),re=io.sha(re.__file__),
                        rad=io.sha(rd.__file__),fs=io.sha(freeze.__file__), sk=q[-1]['sha256'],
                        ph=g[-1]['sha256'],ck=io.visual.CHECKPOINT_SHA,kind=kind,
                        gpu=t.cuda.get_device_name())


if __name__ == '__main__':
    run()
