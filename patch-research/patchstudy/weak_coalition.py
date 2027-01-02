"""Cross-fit AP of a collection of individually poor terms. Evaluator only."""
from stable_terms import *
from direct_verify import replay

KEYS=('p376','weak','strong','band','outside','best_weak')


def cross(j,index,fit,test,p,q,s,Y,L,W,ids):
    mat=p[index].T.contiguous()
    rows={k:[] for k in KEYS}
    ranks={k:[] for k in KEYS}
    parts=[]
    col=int(j)-1
    for i in range(0,len(Y),320):
        sl=slice(i,i+320)
        w=W[sl]
        c=Y[sl,None]
        x=q[sl].gather(1,w)
        valid=w!=ids[c]
        u=fit[c,w]
        weak=valid&(u<50)
        strong=valid&~weak
        assert weak.any(1).all()
        best=u.masked_fill(~weak,-t.inf).argmax(1,True)
        mass=x*weak
        total=mass.sum(1)
        lottery=(mass*test[c,w]).sum(1)/total
        single=test[c,w].gather(1,best).flatten()
        parts.append(t.stack([total*100,weak.sum(1).double(),strong.sum(1).double(),
            (~strong.any(1))*100.,lottery,single],1))
        def block(a):
            return t.zeros_like(q[sl]).scatter_(1,w,x*a)@mat
        a,b=block(weak),block(strong)
        rest=q[sl].scatter(1,w,x*(~valid))@mat
        err=abs(a+b+rest-s[sl][:,index]).max()
        assert err<1.e-10
        scores=dict(p376=s[sl][:,index],weak=a,strong=b,band=a+b,outside=rest,
                    best_weak=mat[w.gather(1,best).flatten()])
        for k,z in scores.items():
            v,r=measure(z,L,Y[sl],True)
            rows[k].append(v)
            ranks[k].append(r)
    rows={k:t.cat(v) for k,v in rows.items()}
    ranks={k:t.cat(v) for k,v in ranks.items()}
    kd=replay(j,rows,ranks,L,Y)
    info=t.cat(parts).cpu().numpy()
    aux=dict(zip(('mass_pct','nweak','nstrong','empty_strong_pct','lottery','single_check'),info.T))
    ap={k:z[:,col].numpy().copy() for k,z in rows.items()}
    # Empty groups have no ordering. KD is replayed on the raw ordering first.
    ap['strong'][aux['nstrong']==0]=0.
    assert abs(ap['best_weak']-aux.pop('single_check')).max()<1.e-6
    print(j,{k:round(float(a.mean()),3) for k,a in ap.items()},flush=True)
    return dict(**ap,**aux),kd


def report(d,y,mask):
    out=dict(n=int(mask.sum()),classes=len(np.unique(y[mask])))
    for k,v in d.items():
        out[k]=interval(v[mask],y[mask])
    for k in ['best_weak','lottery','p376','band']:
        out['weak_minus_'+k]=interval((d['weak']-d[k])[mask],y[mask])
    out['band_minus_outside']=interval((d['band']-d['outside'])[mask],y[mask])
    return out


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
    w=prefix(Q,T)[:,32:].contiguous()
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
    vals,kd=[],[]
    for i,ix in enumerate(folds):
        d,chk=cross(j,ix,tables[1-i],tables[i],p,q,s,Y,gl.cuda()[ix],w,ids)
        vals.append(d)
        kd.append(chk)
    both={k:(v+vals[1][k])/2 for k,v in vals[0].items()}
    assert abs(both['p376'].mean()-prev['diagnostic_only']['all']['metrics']['p376'][0])<1.e-6
    result={k:report(both,y,z) for k,z in masks.items()}
    for k,r in result.items():print(j,k,r['weak_minus_best_weak'],flush=True)
    save('weak_coalition',j,dict(diagnostic_only=result,inputs=sha,partition=info,word_kd=checks,kd=kd,
        seed=42,workers=len(KEYS),bootstrap_by_class=10000,device=t.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
