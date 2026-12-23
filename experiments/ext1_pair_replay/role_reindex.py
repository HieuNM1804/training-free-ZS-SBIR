"""Post-extraction address permutations with every (attention,value) pair preserved."""
from pathlib import Path
from .radial import io,torch as t,np,freeze,normalize,radial,signed_root,metric
from . import radial as rd


def assignment(a,shell):
    ranks = a.argsort(dim=-1,descending=True,stable=True)
    if not shell:
        return ranks
    offset = (t.arange(7,device=a.device)-3).abs()
    x,y = t.meshgrid(offset,offset,indexing='ij')
    group = (4*t.minimum(x,y)+t.maximum(x,y)).flatten()
    assert group.unique().numel()==10
    sorted_in_group = group[ranks].argsort(dim=-1,stable=True)
    result = ranks.gather(2,sorted_in_group)
    return result[:,:,group.argsort(stable=True).argsort()]


def stream(data,ij,sc,mode,stats):
    V,O,op,_ = data
    op = {k:x.double() for k,x in op.items()}
    errs=[]; fractions=[]
    for l in range(0,len(V),64):
        sl=slice(l,l+64)
        a=O['attention'][sl].cuda().double()
        v=V[sl].cuda().double()
        x=v*a.unsqueeze(-1)
        if mode!='native':
            ix=assignment(a,mode=='shell')
            y=x.gather(2,ix[...,None].expand_as(x))
            errs.append((x.sum(2)-y.sum(2)).abs().amax())
            i,j=t.triu_indices(12,12,1,device='cuda')
            fractions.append((ix[:,i]==ix[:,j]).double().mean((1,2)))
            x=y
        m=freeze.linear(x.transpose(1,2).flatten(2),op)
        z=normalize(signed_root(radial(m)[:,ij[0],ij[1]])*sc).float()
        yield l,z
    if mode!='native':
        stats.append([t.stack(errs).max().item(),t.cat(fractions).mean().item()])


def assess(batch,src,g,y):
    idx=t.arange(len(g))
    has=src.bincount(minlength=len(g))>0
    vals=[];err=0.
    for l,v in batch:
        sl=slice(l,l+len(v))
        a=metric.evaluate.batched_metrics(v,y[sl],g,0,100)
        b=metric.evaluate.batched_metrics(v,y[sl],g,200,200)
        for mk,pk,out in [(0,100,a),(200,200,b)]:
            ref=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],g,mk,pk)
            err=max(err,(out[-1]-ref[0]).abs().max().item())
        order=((v+1)*.5).clamp(t.finfo(v.dtype).eps,1).topk(len(g),1,sorted=True).indices
        rank=t.empty_like(order).scatter_(1,order,idx.expand_as(order))
        own=rank.gather(1,src[sl,None].long())
        win=((rank>own)&has&(g==y[sl,None])).sum(1)/99
        vals.append(t.cat([a,win[:,None],b],1).double())
    w=t.cat(vals)
    assert len(w)==14179 and w.isfinite().all() and err<1e-6
    w[:,2]/=src.bincount()[src].double()
    sums=t.zeros(25,5,dtype=t.double).index_add_(0,y.long(),w)
    return sums.numpy(),err


@t.inference_mode()
def run(mode='rank',path=None):
    assert mode in ['rank','shell']
    io.setup();t.set_num_threads(2)
    q,g=[freeze.cached(k) for k in ['sketch','photo']]
    _,labels,src=io.labels(); y=labels[src]
    ij=t.triu_indices(512,512,device='cuda')
    sc=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=t.empty(17100,len(sc),device='cuda')
    stats=[];rows=[];errors=[]
    for ph,qmodes in [(mode,['native',mode]),('native',[mode])]:
        for l,z in stream(g,ij,sc,ph,stats):
            bank[l:l+len(z)]=z
        assert l+len(z)==17100
        print(mode,'gallery',ph,flush=True)
        for sk in qmodes:
            batch=((i,(u@bank.T).cpu()) for i,u in stream(q,ij,sc,sk,stats))
            val,err=assess(batch,src,labels,y)
            print(sk,ph,val.sum(0)/np.array([14179,14179,2500,14179,14179]),flush=True)
            rows.append(val);errors.append(err)
    assert max(a[0] for a in stats)<1e-10
    name=path if path else __file__
    np.savez_compressed(io.OUT/(Path(name).stem+'.npz'),sums=rows,stats=stats,err=errors,n=y.bincount().numpy(),
                        sk=q[-1]['sha256'],ph=g[-1]['sha256'],ck=io.visual.CHECKPOINT_SHA,mode=mode,
                        gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),code=io.sha(name),
                        body=io.sha(__file__),rad=io.sha(rd.__file__))

if __name__=='__main__':
    run()
