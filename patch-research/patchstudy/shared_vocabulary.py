"""Label audit. Compare a shared set, a partition of the set, and ground truth access."""
from stable_terms import *
from direct_verify import replay

KEYS=('p376','common','renorm','anon','anon_norm','shuffle','truth','grouped','anon_grouped')


def cross(j,index,fit,p,q,s,Y,L,ids):
    best,cat=fit.max(0)
    shared=best>=50
    names=ids[ids>=0]
    anon=shared.clone()
    anon[names]=False
    perm=t.randperm(len(shared),generator=t.Generator().manual_seed(42)).to(p.device)
    shuffled=shared[perm]
    sub=p[index]
    def partitioned(mask):
        u=t.nn.functional.one_hot(cat[mask],num_classes=len(fit)).double()
        a,b=q[:,mask]@u,sub[:,mask]@u
        assert (b.sum(1)>0).all()
        return a@(b/b.sum(1,True)).T
    def transfer(mask):
        a,b=q[:,mask],sub[:,mask]
        return a@b.T
    def normalize(raw,mask):
        return raw/sub[:,mask].sum(1)[None]
    common=transfer(shared)
    without=transfer(anon)
    shuffle=transfer(shuffled)
    truth=t.empty_like(common)
    for c in range(len(fit)):
        mask=fit[c]>=50
        assert mask.any()
        truth[Y==c]=q[Y==c][:,mask]@sub[:,mask].T
    scores=dict(p376=s[:,index],common=common,renorm=normalize(common,shared),anon=without,
        anon_norm=normalize(without,anon),shuffle=normalize(shuffle,shuffled),truth=truth,
        grouped=partitioned(shared),anon_grouped=partitioned(anon))
    rows={}
    ranks={}
    col=int(j)-1
    for k,v in scores.items():
        assert t.isfinite(v).all()
        a=[measure(u,L,b,True) for u,b in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(z) for z in zip(*a)]
    metrics={k:v.numpy()[:,[col,2+col,4,5,11]] for k,v in rows.items()}
    print(j,int(shared.sum()),{k:round(v[:,0].mean().item(),3) for k,v in metrics.items()},flush=True)
    scores.clear()
    kd=replay(j,rows,ranks,L,Y)
    counts=dict(shared=int(shared.sum()),names=int(shared[names].sum()),anon=int(anon.sum()),
        unique_groups=int(cat[shared].unique().numel()),anon_groups=int(cat[anon].unique().numel()))
    return metrics,kd,counts


def report(d,y,mask):
    r=dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),metrics={},vs_p376={})
    for k,v in d.items():
        r['metrics'][k]=v[mask].mean(0).tolist()
        r['vs_p376'][k]=interval(v[mask,0]-d['p376'][mask,0],y[mask])
    for a,b in [('grouped','renorm'),('anon_grouped','anon_norm'),('renorm','common'),('renorm','shuffle'),
                ('anon_norm','renorm'),('truth','common')]:
        r[a+'_vs_'+b]=interval(d[a][mask,0]-d[b][mask,0],y[mask])
    return r


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    prev=earlier(j,sha,'tail_capacity')
    old=earlier(j,sha,'error_triad')
    T=T.double()
    p=post(B.double(),T)
    q=t.cat([post(z.double(),T) for z in Q.split(384)])
    s=q@p.T
    fp=f@h.T
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert prev['partition']==info
    ids,sha['evaluation_names']=tags(names,T.device)
    y=Y.cpu().numpy()
    c=int(j)-1
    def assess(x,key):
        z=t.cat([measure(a[:,pi],L,b,False)[0] for a,b in zip(x.split(384),Y.split(384))]).numpy()
        assert abs(z[:,c].mean()-old['metrics'][key][0])<1.e-6
        return z[:,c],z[:,4]>0
    A,a=assess(fp,'fp')
    D,b=assess(s,'p376')
    masks=dict(all=np.ones(len(y),bool),p376_under50=D<50,both_under50=(D<50)&(A<50),
               both_miss=a&b,fp_only=~a&b,p376_only=a&~b,both_hit=~a&~b)
    tables=[]
    checks=[]
    for sub in folds:
        v=p[sub].T
        gt=gl.cuda()[sub]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        u=all_ap(order,gt,len(names),c)
        checks.append(check_words(order,u,gt,c))
        tables.append(u[:,:,0].T.contiguous())
        del v,order
    del fp
    vals,kd,counts=[],[],[]
    for i,ix in enumerate(folds):
        d,chk,count=cross(j,ix,tables[1-i],p,q,s,Y,gl.cuda()[ix],ids)
        counts.append(count)
        vals.append(d)
        kd.append(chk)
    both={k:(v+vals[1][k])/2 for k,v in vals[0].items()}
    assert abs(both['p376'][:,0].mean()-prev['diagnostic_only']['all']['metrics']['p376'][0])<1.e-6
    result={k:report(both,y,z) for k,z in masks.items()}
    print(j,'all',result['all']['vs_p376'],flush=True)
    save('shared_vocabulary',j,dict(diagnostic_only=result,counts=counts,inputs=sha,partition=info,word_kd=checks,kd=kd,
        seed=42,workers=len(KEYS),bootstrap_by_class=10000,device=t.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
