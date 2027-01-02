"""Source-half AP labels are used in this evaluator-only counterfactual, never for inference."""
from stable_terms import *
from direct_verify import replay

KEYS=('p376','common','truth','rival','random_other','pred1','pred2')


def cross(j,index,fit,p,q,s,Y,L,ids):
    own=fit>=50
    sub=p[index].T.contiguous()
    assert own.any(1).all()
    prob=(q@own.double().T)/own.sum(1)
    pred=prob.argsort(dim=1,descending=True,stable=True)
    top=pred[:,0]
    competitor=t.where(Y==top,pred[:,1],top)
    alt=t.randint(0,len(own)-1,(len(Y),),generator=t.Generator().manual_seed(42)).to(Y.device)
    other=alt+(alt>=Y)
    assert ((competitor!=Y)&(other!=Y)).all()
    rows={k:[] for k in KEYS}
    ranks={k:[] for k in KEYS}
    col=int(j)-1
    union=own.any(0)
    common=q[:,union]@sub[union]
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        base=own[Y[sl]]
        first=own[top[sl]]
        def calc(use):
            return (q[sl]*use)@sub
        z=dict(p376=s[sl][:,index],common=common[sl],truth=calc(base),
            rival=calc(base|own[competitor[sl]]),random_other=calc(base|own[other[sl]]),
            pred1=calc(first),pred2=calc(first|own[pred[sl,1]]))
        assert t.equal(z['truth'][Y[sl]==top[sl]],z['pred1'][Y[sl]==top[sl]])
        for k,v in z.items():
            a,b=measure(v,L,Y[sl],True)
            rows[k].append(a)
            ranks[k].append(b)
    rows={k:t.cat(z) for k,z in rows.items()}
    ranks={k:t.cat(z) for k,z in ranks.items()}
    metrics={k:v.numpy()[:,[col,2+col,4,5,11]] for k,v in rows.items()}
    print(j,{k:round(v[:,0].mean().item(),3) for k,v in metrics.items()},flush=True)
    kd=replay(j,rows,ranks,L,Y)
    top1=(Y==top).double().cpu().numpy()
    counts=dict(top1=top1,top2=(pred[:,:2]==Y[:,None]).any(1).double().cpu().numpy(),
        random_is_rival=(competitor==other).double().cpu().numpy())
    return metrics,kd,counts


def report(d,y,mask):
    r=dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),metrics={},vs_p376={})
    for k,v in d.items():
        if v.ndim==1:
            r[k]=interval(v[mask]*100,y[mask])
        else:
            r['metrics'][k]=v[mask].mean(0).tolist()
            r['vs_p376'][k]=interval(v[mask,0]-d['p376'][mask,0],y[mask])
    for a,b in [('rival','random_other'),('rival','truth'),('pred2','pred1'),('truth','pred1')]:
        r[a+'_vs_'+b]=interval(d[a][mask,0]-d[b][mask,0],y[mask])
    a=r['vs_p376']['pred1'][0]
    gain=r['truth_vs_pred1'][0]
    if gain>0:
        share=(5-a)/gain
        acc=r['top1'][0]
        r['fix_fraction_to_plus5']=share
        r['expected_accuracy_pct']=acc+(100-acc)*share
    return r


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    prev=earlier(j,sha,'shared_vocabulary')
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
    both.update({k:(v+counts[1][k])/2 for k,v in counts[0].items()})
    for k in ('p376','truth','common'):
        assert abs(both[k][:,0].mean()-prev['diagnostic_only']['all']['metrics'][k][0])<1.e-6
    result={k:report(both,y,z) for k,z in masks.items()}
    print(j,'all',result['all']['vs_p376'],flush=True)
    save('target_ambiguity',j,dict(diagnostic_only=result,inputs=sha,partition=info,word_kd=checks,kd=kd,
        seed=42,workers=len(KEYS),bootstrap_by_class=10000,device=t.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
