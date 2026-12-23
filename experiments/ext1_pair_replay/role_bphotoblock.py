"""Ext-1 label-aware counterfactual, excluded from deployable methods."""
from pathlib import Path
import os
from .role_b1inverse import io,t,np,nt,pv,source,metric


def donors(R,lab,B):
    top=R.argmax(1).cpu().numpy()
    if B:
        x=R.topk(2,1).values
        z=(x[:,0]-x[:,1]).cpu().numpy()
    else:
        z=t.cat([-t.special.entr(v).sum(1) for v in R.split(512)]).cpu().numpy()
    group=np.unique(np.column_stack([lab,top]),axis=0,return_inverse=True)[1].ravel()
    identity=np.arange(len(top)); order=np.lexsort((z,group));rng=np.random.default_rng(42)
    maps=np.tile(identity,(3,1))
    for a in np.split(order,1+np.flatnonzero(np.diff(group[order]))):
        n=len(a)//2
        if n==0:continue
        ids=np.r_[a[:n],a[-n:]]
        maps[0,ids]=ids[::-1]
        rand=rng.permutation(ids)
        maps[1,rand]=rand[::-1]
    ix=rng.permutation(np.flatnonzero(maps[0]!=identity));maps[2,ix]=ix[::-1]
    assert all(np.array_equal(x[x],identity) for x in maps)
    assert np.all((maps!=identity)==(maps[0]!=identity)) and np.all(group[maps[:2]]==group)
    pairs=[]
    for group in (lab,top):
        a=identity.copy();seed=np.random.default_rng(42)
        for name in np.unique(group[ix]):
            ids=seed.permutation(np.sort(ix[group[ix]==name]))
            assert len(ids)%2==0
            a[ids]=ids[::-1]
        assert np.array_equal(group[a],group) and np.array_equal(a[a],identity)
        assert np.array_equal(a!=identity,maps[0]!=identity)
        pairs.append(a)
    return np.array(pairs),top,z

def exchange(R,index):
    result=t.empty_like(R);ties=0
    for sl in t.arange(len(R),device=R.device).split(128):
        original,order=R[sl].sort(dim=1,descending=True,stable=True)
        donor=R[index[sl]].sort(dim=1,descending=True).values
        replaced=t.empty_like(original).scatter_(1,order,donor)
        assert t.equal(replaced.gather(1,order),donor)
        ties+=((original[:,1:]==original[:,:-1])&(donor[:,1:]!=donor[:,:-1])).sum()
        result[sl]=replaced
    return result,int(ties)


def tie_mean(s,lab,y):
    # Independent diagnostic only. Condition on each rank being positive.
    v,j=((s+1)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).sort(dim=1,descending=True)
    h=(lab[j]==y[:,None]).double();rank=t.arange(1,h.size(1)+1,dtype=t.double)
    new=t.ones_like(h,dtype=t.bool);new[:,1:]=v[:,1:]!=v[:,:-1]
    ix=new.flatten().long().cumsum(0)-1
    num=t.bincount(ix).double();pos=t.bincount(ix,weights=h.flatten())
    before=(h.cumsum(1)-h)[new];start=rank.expand_as(h)[new]
    ex=(pos/num)[ix].view_as(h)
    slope=((pos-1)/(num-1).clamp_min(1))[ix].view_as(h)
    prefix=before[ix].view_as(h)+1+(rank-start[ix].view_as(h))*slope
    return t.stack(((prefix*ex/rank).sum(1)/h.sum(1),ex[:,:100].mean(1)),1)


def assess(Q,G,lab,y,neutral=None):
    rows=[];outside=0
    for i,x in enumerate(Q.split(64)):
        s=(x@G.T).float().cpu();assert s.isfinite().all()
        outside+=int((s.abs()>1).sum());labels=y[64*i:64*i+len(x)]
        a=metric.evaluate.batched_metrics(s,labels,lab,0,100)
        check=metric.metrics.evaluate_batch([(s[-1],labels[-1])],lab,0,100)
        t.testing.assert_close(a[-1],check[0],atol=1.e-6,rtol=0)
        if neutral is not None:neutral.append(tie_mean(s,lab,labels).numpy())
        rows.append(a)
    return t.cat(rows).numpy(),outside

@t.inference_mode()
def measure(R,Q,lab,y,B):
    maps,top,z=donors(R,lab.numpy(),B)
    assert np.isfinite(z).all()
    scores=[];checks=[];neutral=[]
    for i in range(3):
        ties=0
        if i==0:V=R
        else:V,ties=exchange(R,t.as_tensor(maps[i-1],device=R.device))
        rows=[]
        a,b=assess(Q,V,lab,y,rows)
        neutral.append(np.concatenate(rows))
        del V
        scores.append(a);checks.append([ties,b]);print(i,a.mean(0),ties,b,flush=True)
    return dict(neutral=np.array(neutral),scores=np.stack(scores),maps=maps,top=top,z=z,checks=np.array(checks))


@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);r,c=nt.cached();B=k=='B'
    lab=t.from_numpy(r['g']);y=lab[r['s']];q,g=[c[h].cuda() for h in 'qg']
    if B:
        m=pv.rebuild(*c['W']);a=m.output_atoms
        P=source(m,q).softmax(1);Q=P/(P@a).norm(dim=1,keepdim=True)
        R=g.double()@a.T
        base,_=assess(pv.query(m,q,601,30.),g,lab,y)
    else:
        x,f=c['N'].cuda();Q=(100*(q@x.T)).softmax(1);R=(100*(g@f.T)).softmax(1)
        base=None
    assert Q.size(1)==R.size(1)==(601 if B else 32875)
    result=measure(R,Q,lab,y,B)
    if base is None:base=result['scores'][0]
    assert abs(base-r[k][:,:2]).mean(0).max()<1.e-6
    name='role_'+k.lower()+'photoblock'
    np.savez_compressed(io.OUT/(name+'.npz'),**result,base=base,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),ck=r['ck'],
        dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),pv=io.sha(pv.__file__),
        caller=io.sha(Path(__file__).with_name(name+'.py')),src=io.sha(Path(__file__).with_name('role_b1inverse.py')))


if __name__=='__main__':run('B')
