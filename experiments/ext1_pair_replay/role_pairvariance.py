"""Exact conditional second moment within opposite orientations of an unordered pair."""
from pathlib import Path
from .role_displace import io, freeze, metric, t, np, re, rd, signed_root, normalize
from . import role_displace as move


def split(v, a, op, pairs):
    a = a / a.sum(-1,keepdim=True)
    # For each unordered pair i<j, x has i as its destination and y has j.
    i,j = pairs
    n = a.size(-1)
    d = (v[:,:,i]-v[:,:,j])/n
    def project(weight):
        return freeze.linear((d*weight[...,None]).transpose(1,2).flatten(2),op)
    x,y = project(a[:,:,i]), -project(a[:,:,j])
    r,s = x.norm(dim=2,keepdim=True), y.norm(dim=2,keepdim=True)
    total = r+s
    safe = t.where(total>0,total,1.)
    unit = lambda x,r:x/t.where(r>0,r,1.)
    u,w = unit(x,r),unit(y,s)
    mean = (x+y)/safe
    net = (x+y)/safe.sqrt()
    dev = (r*s/safe).sqrt()*(u-w)
    check = (r*(u-mean)+s*(w-mean)).abs().amax()
    return net,dev,check


def extract(v, a, op, pairs, mode, verify):
    net,dev,check = split(v,a,op,pairs)
    norm = lambda x:x.square().sum((1,2))
    r,s = norm(net),norm(dev)
    m = net if mode=='net' else dev
    M = m.mT@m
    if verify:
        expected,total,_ = move.messages(v,a,op,'independent')
        direct = rd.radial(expected)
        err = (net.mT@net+dev.mT@dev-direct).norm()/direct.norm()
        t.testing.assert_close(expected.sum(1),total,atol=1.e-9,rtol=1.e-9)
        return err
    return M, check, s/(s+r)


def stream(data, ij, sc, mode, errors, stats):
    V,O,op,_ = data
    pairs = t.triu_indices(49,49,1,device='cuda')
    es,ss = [], []
    for l in range(0,len(V),16):
        sl = slice(l,l+16)
        v,a = V[sl].cuda(),O['attention'][sl].cuda()
        if l==0:
            err = extract(v[:2].double(),a[:2].double(),{k:x.double() for k,x in op.items()},
                          pairs,mode,True)
            assert err<1.e-10,err
        M, e, s = extract(v,a,op,pairs,mode,False)
        f = normalize(signed_root(M[:,ij[0],ij[1]])*sc)
        es.append(t.stack([e,(f.norm(dim=1)-1).abs().amax()]))
        ss.append(s)
        if l%8192==0:
            print(mode,l,float(err),t.stack(es).amax(0).tolist(),flush=True)
        yield l,f
    assert l+len(v)==len(V)
    e = t.stack(es).amax(0)
    assert e.max()<1.e-5,e
    stats.append(t.cat(ss).double().mean().item())
    errors.append([err.item(),*e.tolist()])


@t.inference_mode()
def run(path=__file__,mode='net'):
    assert mode in ('net','deviation')
    io.setup()
    t.set_num_threads(2)
    q,g = [freeze.cached(k) for k in ['sketch','photo']]
    ij = t.triu_indices(512,512,device='cuda')
    sc = (1+(ij[0]!=ij[1]).float()).sqrt()
    bank = t.empty(17100,len(sc),device='cuda')
    errors,stats=[],[]
    for i,z in stream(g,ij,sc,mode,errors,stats):
        bank[i:i+len(z)] = z
    assert i+len(z)==17100
    print('gallery',stats,flush=True)
    _,lab,src = io.labels()
    y = lab[src]
    batch = ((l,(z@bank.T).cpu()) for l,z in stream(q,ij,sc,mode,errors,stats))
    sums,err = re.assess(batch,src,lab,y)
    print('scores',mode,sums.sum(0)/np.array([14179,14179,2500,14179,14179]),stats,flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),sums=sums,n=y.bincount().numpy(),mode=mode,
                        errs=errors,ev=io.sha(metric.evaluate.__file__),err=err,fraction=stats,
                        code=io.sha(path),body=io.sha(__file__),re=io.sha(re.__file__),move=io.sha(move.__file__),
                        rad=io.sha(rd.__file__),fs=io.sha(freeze.__file__),sk=q[-1]['sha256'],
                        ph=g[-1]['sha256'],ck=io.visual.CHECKPOINT_SHA,gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
