"""Label-only intervention audit. Source-half terms never define a deployable score."""
from stable_terms import *
from direct_verify import replay

KEYS=('fp','p376','resort','concentrate','promote','alone','fp_pick')


def options(x,f,T,ids,truth,word):
    # Source AP uses only the other half and ground truth, mixed only in the evaluator.
    w=ids[:,32:].contiguous()
    allowed=w!=truth[:,None]
    values=word.gather(1,w)
    sorted_ids=values.masked_fill(~allowed,-1).argsort(dim=1,descending=True,stable=True)
    best=w.gather(1,sorted_ids[:,:1])
    raw=(f.double()@T.T).gather(1,w)
    pick=w.gather(1,raw.masked_fill(~allowed,-t.inf).argmax(1,True))
    head=ids[:,:1]
    z=x.gather(1,w)
    mass=(z*allowed).sum(1,True)
    ordered=t.where(allowed,z,0.).sort(1,descending=True).values
    r=x.scatter(1,w.gather(1,sorted_ids),ordered)
    r.scatter_(1,w,t.where(allowed,r.gather(1,w),z))
    c=x.scatter(1,w,z*(~allowed)).scatter_(1,best,mass)
    b=x.scatter(1,head,x.gather(1,best)).scatter_(1,best,x.gather(1,head))
    assert all(float((u.sum(1)-1).abs().max())<1.e-10 for u in [r,c,b])
    assert ((pick!=truth[:,None])&(best!=truth[:,None])).all()
    return dict(resort=r,concentrate=c,promote=b),best.flatten(),pick.flatten(),mass.flatten()


def eval_fold(j,sub,word,Y,L,q,p,ids,first,f,T,s,fp):
    rows,ranks={k:[] for k in KEYS},{k:[] for k in KEYS}
    mat=p[sub].T.contiguous()
    equal=[]
    budget=[]
    for i in range(0,len(Y),320):
        sl=slice(i,i+320)
        v,best,pick,mass=options(q[sl],f[sl],T,first[sl],ids[Y[sl]],word[Y[sl]])
        scores=dict(fp=fp[sl][:,sub],p376=s[sl][:,sub],alone=mat[best],fp_pick=mat[pick])
        scores.update({k:a@mat for k,a in v.items()})
        equal.append((best==pick).cpu())
        budget.append(mass.cpu())
        for k in KEYS:
            a,b=measure(scores[k],L,Y[sl],True)
            rows[k].append(a)
            ranks[k].append(b)
    rows={k:t.cat(v) for k,v in rows.items()}
    ranks={k:t.cat(v) for k,v in ranks.items()}
    kd=replay(j,rows,ranks,L,Y)
    col=int(j)-1
    result={k:z.numpy()[:,[col,col+2,4,5,11]] for k,z in rows.items()}
    extra=dict(fp_equal_pct=t.cat(equal).numpy()*100.,budget_pct=t.cat(budget).numpy()*100.)
    return result,kd,extra


def analyze(maps,aux,y,mask):
    base=maps['p376'][mask]
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
        stats={k:interval(v[mask],y[mask]) for k,v in aux.items()},
        metrics={k:z[mask].mean(0).tolist() for k,z in maps.items()},
        delta={k:interval(v[mask,0]-base[:,0],y[mask]) for k,v in maps.items() if k!='p376'})


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    old=earlier(j,sha,'error_triad')
    prior=earlier(j,sha,'stable_terms')
    T=T.double()
    p=post(B.double(),T)
    q=t.cat([post(z.double(),T) for z in Q.split(384)])
    s=q@p.T
    fp=f@h.T
    first=prefix(Q,T)
    print(j,'P376 and FP scores fixed',flush=True)
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==prior['partition']
    ids,sha['evaluation_names']=tags(names,T.device)
    y=Y.cpu().numpy()
    col=int(j)-1
    def blank(v,key):
        z=t.cat([measure(a[:,pi],L,b,False)[0] for a,b in zip(v.split(384),Y.split(384))])
        assert abs(z[:,col].mean().item()-old['metrics'][key][0])<1.e-6
        return z[:,4].numpy()>0
    a=blank(fp,'fp')
    b=blank(s,'p376')
    masks=dict(all=np.ones(len(y),bool),both_miss=a&b,fp_only=~a&b,p376_only=a&~b,both_hit=~a&~b)
    sets=[]
    meta=[]
    kd=[]
    checks=[]
    for i,source in enumerate(folds):
        other=folds[1-i]
        v=p[source].T
        gt=gl.cuda()[source]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        u=all_ap(order,gt,len(names),col)
        checks.append(check_words(order,u,gt,col))
        del order,v
        print(j,i,'source fixed',checks[-1],flush=True)
        r,k,z=eval_fold(j,other,u[:,:,0].T.contiguous(),Y,gl.cuda()[other],q,p,ids,first,f,T,s,fp)
        print(j,i,{name:round(e[:,0].mean(),3) for name,e in r.items()},flush=True)
        sets.append(r)
        meta.append(z)
        kd.append(k)
    def avg(items):
        return {k:(items[0][k]+items[1][k])/2 for k in items[0]}
    out={k:analyze(avg(sets),avg(meta),y,mask) for k,mask in masks.items()}
    print(j,'crossfit',out['all']['delta'],flush=True)
    save('tail_capacity',j,dict(diagnostic_only=out,inputs=sha,partition=info,word_kd=checks,kd=kd,
        seed=42,workers=len(KEYS),bootstrap_by_class=10000,device=t.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
