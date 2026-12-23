"""Change only the fraction of patch-varying content in V, at fixed total energy."""
from pathlib import Path
from . import role_writebind as wb, radial as rd
from .radial import torch as t, io, np, metric, freeze


def bisect(v):
    u = v.mean(2, keepdim=True)
    d = v-u
    norm = lambda x: x.square().sum((1,2,3),keepdim=True).sqrt()
    a, b, length = norm(u.expand_as(v)), norm(d), norm(v)
    bad = (a == 0) | (b == 0)
    changed = t.where(bad, v, (u/t.where(bad,1.,a) + d/t.where(bad,1.,b))*(length/2**.5))
    ratio = lambda x: (norm(x-x.mean(2,keepdim=True))/t.where(length>0,length,1.)).square()
    errors = t.stack([(norm(changed)-length).abs().amax(),
                      t.where(bad,0.,(ratio(changed)-.5).abs()).amax(),
                      ((u*d).sum((1,2,3))).abs().amax()])
    return changed, ratio(v).flatten(), bad.sum(), errors


def assess(rows):
    _, lab, src = io.labels()
    y = lab[src]
    output, errors = [], []
    for i,x in rows:
        assert i == sum(len(v) for v in output)
        truth = y[i:i+len(x)]
        result = []
        for m, p in ((0,100),(200,200)):
            a = metric.evaluate.batched_metrics(x,truth,lab,m,p)
            ref = metric.metrics.evaluate_batch([(x[-1],truth[-1])],lab,m,p)
            errors.append((a[-1]-ref[0]).abs().amax())
            result.append(a)
        output.append(t.cat(result,1))
    out = t.cat(output)
    err = t.stack(errors).max().item()
    assert out.shape==(14179,4) and out.isfinite().all() and err<1.e-6
    print(out.double().mean(0),err,flush=True)
    return out.numpy(), err


def save(path, x, err, q, g, values, errors, count, **kwargs):
    rho = t.cat(values).cpu()
    e = t.stack(errors).amax(0).cpu().numpy()
    print('errs',e, 'degenerate',count,'mean rho',rho.mean().item(),flush=True)
    assert e.max()<1.e-8 and len(rho)==14179
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),x=x,err=err,e=e,count=count,
                        rho=rho.numpy(),sk=q,ph=g,code=io.sha(path),core=io.sha(__file__),
                        rad=io.sha(rd.__file__),fs=io.sha(freeze.__file__),
                        gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,
                        ev=io.sha(metric.evaluate.__file__), wb=io.sha(wb.__file__),**kwargs)


@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(2)
    q,g = [freeze.cached(k) for k in ('sketch','photo')]
    ij = t.triu_indices(512,512,device='cuda')
    sc = (1+(ij[0]!=ij[1]).double()).sqrt()
    bank = t.empty(17100,len(sc),device='cuda')
    for i,z in wb.stream((g[0],g[1]['attention'],None,None,g[2],g[3]['sha256']),'11',ij,sc):
        bank[i:i+len(z)] = z
    assert i+len(z)==17100
    print('gallery',flush=True)
    errors, ratios, count = [], [], 0
    values = t.empty_like(q[0],dtype=t.double)
    for i in range(0,len(values),64):
        sl = slice(i,i+64)
        u, rho, m, err = bisect(q[0][sl].cuda().double())
        errors.append(err)
        ratios.append(rho)
        count += int(m.item())
        values[sl] = u.cpu()
    data = (values,q[1]['attention'],None,None,q[2],q[3]['sha256'])
    rows = ((l,(z@bank.T).cpu()) for l,z in wb.stream(data,'11',ij,sc))
    a,err = assess(rows)
    save(__file__,a,err,q[3]['sha256'],g[3]['sha256'],ratios,errors,count)


if __name__=='__main__':
    run()
