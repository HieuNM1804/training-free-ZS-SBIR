"""Paired test on sketch counterfactuals. Frozen FP, no gallery statistics."""
from gallery import *
from counter import batches
from pairmetrics import metadata,pairs,assess,ref_eval,readfeat
import torch.nn.functional as F

def hypotheses(v,raw,bank):
    q=t.cat([device(v,x) for x in t.from_numpy(raw.reshape(-1,224,224,3)).split(96)]).view(len(raw),33,-1)
    b=q[:,0]; c,r,z,l=q[:,1:].chunk(4,1);s=b@bank.T
    # Keep only losses on removal: an omitted detail cannot contradict a photo.
    def drop(views):return s[:,None]-views@bank.T
    D=drop(c)-drop(r);E=drop(l)-drop(r);N=drop(z)-drop(r)
    # A horizontal prior for omission, estimated from the sketch alone.
    density=t.tensor(raw[:,0],device=s.device).float().mean(-1)<200
    area=density.float().mean((1,2)); med=t.tensor(.06,device=s.device)
    gate=med/(med+area[:,None]);w=D.relu().mean(1); rev=(-D).relu().mean(1)
    def low(d):return d.relu().sort(1).values[:,:4].mean(1)
    def high(d):return d.relu().sort(1).values[:,4:].mean(1)
    alt={'fp':s,'cf':s+D.mean(1),'omit':s+w,'reverse':s+rev,'minus_reverse':s-rev,'abs':s+D.abs().mean(1),
         'sparse':s+gate*high(D)+(1-gate)*low(D),'dense':s+(1-gate)*high(D)+gate*low(D),
         'fixed':s+(high(D)+low(D))*.5,'local':s+gate*high(E)+(1-gate)*low(E),'sham':s+gate*high(N)+(1-gate)*low(N),
         'one':s+high(D),'many':s+low(D),'average':(s+(c@bank.T).sum(1)+(r@bank.T).sum(1))/17}
    return alt,area

@t.inference_mode()
def test(split):
    v=load();names,g,y,q,x=paths(split);m,l,p,src=metadata();bank=readfeat('p_fp')
    old=np.load('pilot-meta.npz')['indices'];skip=set(m['queries'][old]);oldsrc=set(src[old].tolist())
    keep=np.array([int(i) not in oldsrc for i in src.cpu()]);rng=np.random.default_rng(43)
    ix=np.sort(np.concatenate([rng.choice(np.flatnonzero((x.numpy()==c)&keep),32,replace=False) for c in range(len(names))]))
    assert not set(src[ix].tolist())&oldsrc
    u=l[ix];o=src[ix];store={};audit=[];areas=[];tm=time.monotonic();count=0;log('start',len(ix))
    for raw,checks in batches(Images([q[i] for i in ix]),workers=3,n=4):
        scores,area=hypotheses(v,raw,bank);areas.append(area.cpu().numpy());audit.append(checks)
        for key,s in scores.items():store.setdefault(key,[]).append(s.cpu())
        count+=len(raw)
        if not count%100:log('q',count)
    cost=time.monotonic()-tm;log('timing',cost)
    base=t.cat(store['fp']).cuda();hn,hp=pairs(base,u,p,o);out={};tiny={}
    # Compare inversions on the original FP top 200 vs the rest.
    ids=base.topk(200,1).indices
    labels=p[ids]==u[:,None]
    def flips(v):
        aa=[]
        for i in range(0,len(v),64):
            j=slice(i,i+64);scores=v[j].gather(1,ids[j]);s0=base[j].gather(1,ids[j]);z=labels[j];select=z[:,:,None]&~z[:,None,:]
            a=scores[:,:,None]>scores[:,None,:];b=s0[:,:,None]>s0[:,None,:]
            aa.append(t.stack([(select&~b&a).sum((1,2)),(select&b&~a).sum((1,2)),select.sum((1,2))],1).cpu().numpy())
        return np.vstack(aa)
    for key,li in store.items():
        s=t.cat(li).cuda();a=assess(split,s,u,p,o,hn,hp);test_idx,exact=ref_eval(s,u,p,split)
        assert np.abs(a[test_idx,:2]-exact).max()<.0002
        f=flips(s);out[key]=np.column_stack([a,f]);log(key,a[:,:2].mean(0),f.sum(0))
    np.savez('asym.npz',**out);np.savez('asym-meta.npz',indices=ix,area=np.concatenate(areas),audit=np.vstack(audit),seconds=cost,peak=t.cuda.max_memory_allocated(),evaluate=time.monotonic()-tm-cost);log('done')
if __name__=='__main__':test(sys.argv[1])
