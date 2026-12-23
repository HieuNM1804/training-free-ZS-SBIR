"""Matched-domain diagnostic only. No reference is used to construct any descriptor."""
from pathlib import Path
from .radial import torch as t, np, io, metric, freeze
from . import role_reindex as re, radial as rd


def measure(scores, query, ref, cl):
    """Threshold precision at weighted positives, and the positive-negative score margin."""
    assert scores.shape == (len(query),len(ref))
    v,k = scores.sort(dim=1,descending=True,stable=True)
    rev = (-v).contiguous()
    last = t.searchsorted(rev,rev,right=True)-1
    j = ref[k]
    weights = ref.bincount(minlength=len(cl)).double().reciprocal()
    mass = (j!=query[:,None])*weights[j]
    pos = mass*(cl[j]==cl[query][:,None])
    target = cl.bincount()[cl[query]]-1
    other = len(cl)-1-target
    seen = mass.cumsum(1)
    good = pos.cumsum(1)
    prec = good / t.where(seen>0,seen,1.)
    a = (pos*prec.gather(1,last)).sum(1)/target
    margin = (v*pos).sum(1)/target - (v*(mass-pos)).sum(1)/other
    errors = t.stack([(good[:,-1]-target).abs(),(seen[:,-1]+1-len(cl)).abs()])
    return t.stack([a,margin],1),errors.amax()


def summarize(scores, query, ref, cl, device):
    q,r,c = [x.to(device) for x in (query,ref,cl)]
    vals,errors = [],[]
    for b in range(0,len(q),64):
        sl = slice(b,b+64)
        v,e = measure(scores[sl].to(device),q[sl],r,c)
        vals.append(v)
        errors.append(e)
    result = t.cat(vals).cpu()
    e = t.stack(errors).amax().item()
    assert e<1.e-7 and result.isfinite().all() and result[:,0].min()>=0 and result[:,0].max()<=1+1.e-8
    by_id = t.zeros(len(cl),2,dtype=t.double).index_add_(0,query,result)/query.bincount()[:,None]
    by_class = t.zeros(cl.max().item()+1,2,dtype=t.double).index_add_(0,cl,by_id)/cl.bincount()[:,None]
    return by_class,result[:,0],e


def geometry(q,p,inv,cl,device):
    """Independent calculation using only differences of per-source means."""
    means,within = [],[]
    for c in range(cl.max().item()+1):
        idx = t.where(cl==c)[0]
        take = t.where(cl[inv]==c)[0]
        local = t.searchsorted(idx,inv[take])
        avg = t.zeros(len(idx),p.shape[1],device=device,dtype=t.double)
        avg.index_add_(0,local.to(device),q[take].to(device,dtype=t.double))
        dif = avg/local.bincount().to(device)[:,None]-p[idx].to(device,dtype=t.double)
        m = dif.mean(0)
        within.append((len(idx)*m.square().sum()-dif.square().sum(1).mean())/(len(idx)-1))
        means.append(m)
    m = t.stack(means)
    across = ((m.sum(0)-m)*m).sum(1)/(len(m)-1)
    return ((t.stack(within)-across)/2).cpu()


def features(data,mode,ij,scale):
    if mode=='R':
        yield from re.stream(data,ij,scale,'native',[])
    else:
        assert mode=='fixed'
        for l,z in enumerate(data[1]['visual'].split(64)):
            yield 64*l,z.cuda()


def self_scores(bank):
    return t.cat([(u@bank.T).cpu() for u in bank.split(64)])


@t.inference_mode()
def run(path=__file__,mode='R'):
    io.setup()
    t.set_num_threads(2)
    q,g = [freeze.cached(k) for k in ('sketch','photo')]
    ij = t.triu_indices(512,512,device='cuda')
    scale = (1+(ij[0]!=ij[1]).double()).sqrt()
    dim = len(scale) if mode=='R' else 512
    bank = t.empty(17100,dim,device='cuda')
    for l,z in features(g,mode,ij,scale):
        bank[l:l+len(z)] = z
    assert l+len(z)==17100
    print('gallery',mode,flush=True)
    # All descriptors and all official sketch-photo scores precede label use.
    Q = t.empty(14179,dim)
    all_scores = t.empty(14179,17100)
    for l,z in features(q,mode,ij,scale):
        sl = slice(l,l+len(z))
        Q[sl] = z.cpu()
        all_scores[sl] = (z@bank.T).cpu()
    assert l+len(z)==14179 and all_scores.isfinite().all()
    _,lab,src = io.labels()
    lab,src = lab.long(),src.long()
    ids,inv = src.unique(return_inverse=True)
    cl,y = lab[ids],lab[src]
    assert len(ids)==2500 and len(cl.bincount())==25 and cl.bincount().eq(100).all()
    ip = t.arange(len(ids))
    official,err = [],0.
    for b,scores in enumerate(all_scores.split(64)):
        target = y[64*b:64*b+len(scores)]
        out = metric.evaluate.batched_metrics(scores,target,lab,0,100)
        ctrl = metric.metrics.evaluate_batch([(scores[-1],target[-1])],lab,0,100)
        err = max(err,(out[-1]-ctrl[0]).abs().max().item())
        official.append(out)
    official = t.cat(official)
    assert err<1.e-6 and official.shape==(14179,2)
    print('official',mode,official.double().mean(0).tolist(),err,flush=True)
    SP = all_scores[:,ids]
    del all_scores
    P = bank[ids.cuda()]
    PP = self_scores(P)
    pcpu = P.cpu()
    del P
    bank = bank[:len(Q)]
    bank.copy_(Q)
    SS = self_scores(bank)
    del bank
    rows,paired,errors = [],[],[]
    for name,s,qid,rid in [('SS',SS,inv,inv),('SP',SP,inv,ip),('PS',SP.T.contiguous(),ip,inv),('PP',PP,ip,ip)]:
        row,ap,e = summarize(s,qid,rid,cl,'cuda')
        print(name,row.mean(0).tolist(),e,flush=True)
        rows.append(row)
        errors.append(e)
        if name[0]=='S':
            paired.append(ap)
    pred = geometry(Q,pcpu,inv,cl,'cuda')
    linear = (rows[0]-rows[1]-rows[2]+rows[3])[:,1]/2
    delta = (pred-linear).abs().max().item()
    print('linear check',delta,flush=True)
    assert delta<1.e-6
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),mode=mode,raw=official.numpy(),
                        scores=t.stack(rows).numpy(),paired=t.stack(paired).numpy(),pred=pred.numpy(),
                        src=src.numpy(),y=y.numpy(),g=lab.numpy(),errs=errors,err=err,
                        ev=io.sha(metric.evaluate.__file__),code=io.sha(path),body=io.sha(__file__),
                        re=io.sha(re.__file__),rad=io.sha(rd.__file__),fs=io.sha(freeze.__file__),
                        sk=q[-1]['sha256'],ph=g[-1]['sha256'],ck=io.visual.CHECKPOINT_SHA,
                        gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
