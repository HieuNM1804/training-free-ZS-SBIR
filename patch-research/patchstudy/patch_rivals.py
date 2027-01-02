"""Use AP labels only after freezing scores for each patch. All outputs are diagnostics."""
from stable_terms import *
from direct_verify import replay

KEYS=('fp','truth','rival','random_other','predicted')


def concept_votes(Q,f,V,tables,T):
    dictionary=t.cat([(u>=50).double().T for u in tables],1)
    dictionary/=dictionary.sum(0,keepdim=True)
    assert t.isfinite(dictionary).all()
    out=[]
    for i in range(0,len(f),48):
        sl=slice(i,i+48)
        z=t.cat([Q[sl,None],f[sl,None],V[sl,1:].cuda()],1)
        votes=((90*z.double())@T.T).softmax(2)@dictionary
        out.append(votes.log())
        if i%3072==0:print('sketch',i,flush=True)
    return t.cat(out).chunk(2,2)


def cross(j,index,z,f,h,V,Y,L):
    q,fp=z[:,0],z[:,1]
    local=z[:,2:]
    winning=local.argmax(2)
    coverage=t.zeros_like(q).scatter_(1,winning,1).bool()
    groups=coverage.sum(1)
    row=t.arange(len(q),device=q.device)
    pred=q.argsort(dim=1,descending=True,stable=True)
    rank=(pred==Y[:,None]).long().argmax(1)+1
    fprank=(fp.argsort(dim=1,descending=True,stable=True)==Y[:,None]).long().argmax(1)+1
    top=pred[:,0]
    alt=t.randint(0,q.size(1)-1,(len(Y),),generator=t.Generator().manual_seed(42)).to(q.device)
    other=alt+(alt>=Y)
    rival=t.where(top==Y,pred[:,1],top)
    read=lambda y:local[row,:,y]
    hit=coverage[row,Y]
    F=fprank<=groups
    Q=rank<=groups
    info=dict(top1=rank==1,top2=rank<=2,groups=groups,patch=hit,fp_equal=F,q_equal=Q,
              unique=hit&~F&~Q,above=(read(Y)>read(rival)).any(1),wrong_top2=rank>2)
    info={k:(v.double()*(100 if v.dtype==t.bool else 1)).cpu().numpy() for k,v in info.items()}
    take=dict(truth=read(Y),rival=read(Y)-read(rival),random_other=read(Y)-read(other),
              predicted=read(top)-read(pred[:,1]))
    hmat=h[index].T
    vec=dict(fp=f)
    for k,s in take.items():
        v=V[t.arange(len(V)),s.argmax(1).cpu()+1].cuda()
        vec[k]=v
    rows,ranks={},{}
    col=int(j)-1
    for k,u in vec.items():
        score=u@hmat
        r=[measure(v,L,c,True) for v,c in zip(score.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(z) for z in zip(*r)]
    metrics={k:v.numpy()[:,[col,2+col,4,5,11]] for k,v in rows.items()}
    print(j,'counts',{k:round(float(v.mean()),2) for k,v in info.items()},flush=True)
    print(j,'ap',{k:round(float(v[:,0].mean()),3) for k,v in metrics.items()},flush=True)
    kd=replay(j,rows,ranks,L,Y)
    return metrics,kd,info


def report(v,y,mask):
    d=dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),features={},metrics={},vs_fp={})
    ci=lambda x:interval(x[mask],y[mask])
    for k,x in v.items():
        if x.ndim==1:
            d['features'][k]=ci(x)
        else:
            d['metrics'][k]=x[mask].mean(0).tolist()
            d['vs_fp'][k]=ci(x[:,0]-v['fp'][:,0])
    for k in ['truth','random_other','predicted']:
        d['vs_'+k]=ci(v['rival'][:,0]-v[k][:,0])
    d['patch_minus_fp']=ci(v['patch']-v['fp_equal'])
    d['patch_minus_q']=ci(v['patch']-v['q_equal'])
    return d


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prev=earlier(j,sha,'target_ambiguity')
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
    del s,p,q
    votes=concept_votes(Q,f,V,tables,T)
    vals=[]
    kd=[]
    for i,ix in enumerate(folds):
        d,chk,count=cross(j,ix,votes[1-i],f,h,V,Y,gl.cuda()[ix])
        vals.append({**d,**count})
        kd.append(chk)
    both={k:(v+vals[1][k])/2 for k,v in vals[0].items()}
    for name in ['top1','top2']:
        assert abs(both[name].mean()-prev['diagnostic_only']['all'][name][0])<1.e-6
    result={k:report(both,y,z) for k,z in masks.items()}
    # Condition on a miss in the corresponding source fold; cluster the repeated trials by class.
    full={k:np.concatenate([v,vals[1][k]]) for k,v in vals[0].items()}
    result['miss_top2_trials']=report(full,np.tile(y,2),full['wrong_top2']>0)
    print(j,'all',result['all']['vs_fp'],flush=True)
    save('patch_rivals',j,dict(diagnostic_only=result,inputs=sha,partition=info,word_kd=checks,kd=kd,
        seed=42,workers=len(KEYS),bootstrap_by_class=10000,device=t.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
