"""Evaluation only. How many word nominations are needed even with an AP oracle?
Replace exactly one Q probability by the largest value on the sketch grid.
The next common scale is positive and does not affect ranking.
"""
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,measure,init,save
from oracle_text_report import bootstrap,Readouts,load,Images,paths,encode
from patch_word_pairs import inputs
from patch_text_factor import replay

DEPTH=[1,2,4,8,16,32]


def nominations(x,q,T):
    z=post(t.cat([x,q[:,None]],1),T)
    Q=z[:,50]
    M=z[:,1:50].amax(1)
    order=t.stack([s.argsort(dim=1,descending=True,stable=True)[:,:64] for s in (z[:,0],Q,M)],1)
    return Q,M,order


def update(Q,M,ids,B):
    n,k=ids.shape
    qscore=Q@B.T
    delta=(M-Q).gather(1,ids)
    V=B.T.index_select(0,ids.flatten()).view(n,k,-1)
    changed=qscore[:,None,:]+delta[:,:,None]*V
    return t.cat([qscore[:,None,:],changed],1)


def pixels(j,x,q,b,T):
    model=Readouts(load())
    _,g,_,qs,_=paths('sketchy_'+j)
    def read(ds,i):
        a=Images([ds[k] for k in i])
        z=t.stack([a[k] for k in range(len(i))]).cuda()
        e=encode(model.v,(z.permute(0,3,1,2).contiguous().float()/255-model.mu)/model.sd)
        return z,e
    def calc(i,k):
        z,(F,Q,_,_)=read(qs,i)
        _,v=model.read(model.stem(z))
        feat=t.cat([F[:,None],model.message(v)],1)
        _,(_,_,B,_)=read(g,k)
        V,M,order=nominations(feat,Q,T)
        ids=order[:,:2,0]
        val=update(V,M,ids,post(B,T))
        return val,ids
    n=8
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    Q,M,order=nominations(x[iq],q[iq],T)
    ids=order[:,:2,0]
    B=post(b,T)
    raw=update(Q,M,ids,B)
    high=raw.argmax(2).flatten().tolist()
    m=len(high)
    def test(i,k):
        v,probed=calc(i,k)
        assert t.equal(probed,ids[[iq.index(a) for a in i]])
        return v
    a=t.stack([test([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    z=test(iq,ig)
    u=test(iq[::-1]+iq[:2],high+ig+ig[::-1])
    d=test(iq,high+ig)
    e=test(iq[::-1]+iq,ig)
    err=max(float(s.abs().max()) for s in [a-z.diagonal(dim1=0,dim2=2).T,
        z-raw[:,:,ig],z-u[:n,:,m:m+n].flip(0),z-u[:n,:,m+n:].flip([0,2]),
        z[:2]-u[n:,:,m:m+n],z-d[:,:,m:],d-raw[:,:,high+ig],z-e[n:],z-e[:n].flip(0)])
    assert err<2.e-4
    return dict(max_abs=err,tol=2.e-4,identical_top=True,n=n,
       higher=(raw.amax(2)>raw[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def estimate(j,x,q,b,T,indices,gl,y):
    orders=[t.tensor(v,device=T.device) for v in indices]
    labels=[t.tensor(gl[v],device=T.device) for v in indices]
    Y=t.tensor(y,device=T.device)
    B=post(b,T)
    parts=[]
    names=[]
    checks=[[] for _ in orders]
    err=[]
    t0=time.monotonic()
    for i in range(0,len(x),16):
        sl=slice(i,i+16)
        Q,M,ids=nominations(x[sl],q[sl],T)
        n=len(Q)
        names.append(ids)
        out=update(Q,M,ids.flatten(1),B)
        if not i%2048:
            fix=Q[0].repeat(192,1)
            fix.scatter_(1,ids[0].view(192,1),M[0,ids[0].flatten(),None])
            err.append(float((fix@B.T-out[0,1:]).abs().max()))
        s=out.flatten(0,1)
        yy=Y[sl].repeat_interleave(193)
        metrics=[]
        for l,(idx,L) in enumerate(zip(orders,labels)):
            val,o=measure(j,s.index_select(1,idx),L,yy)
            metrics.append(val.view(n,193,5))
            if not i%2048:
                r=o[:193]
                rr=t.empty_like(r,dtype=t.float32)
                rr.scatter_(1,r,t.arange(1,len(idx)+1,device=T.device,dtype=t.float32).expand_as(r))
                checks[l].append(((1-rr/(len(idx)+1)).cpu(),yy[:193].cpu(),val[:193,:2].cpu()))
        parts.append(t.stack(metrics,1))
        del s,out,o
        if not i%2048 or i+16>=len(x):
            t.cuda.synchronize()
            print(j,min(i+16,len(x)),round(time.monotonic()-t0,1),flush=True)
    assert max(err)<1.e-11
    a=t.cat(parts).cpu().numpy()
    assert a.shape==(len(y),3,193,5) and np.isfinite(a).all()
    kd=[replay(s,L,j) for s,L in zip(checks,labels)]
    return a,t.cat(names).cpu().numpy(),dict(kd=kd,max_direct_error=max(err))


def select(a,ix):
    row=np.arange(len(a))
    def one(fold):
        return ix[a[:,fold,:,0][:,ix].argmax(1)]
    i,u,v=map(one,[0,1,2])
    return dict(full=a[row,0,i],held=.5*(a[row,2,u]+a[row,1,v]))


def masks(ids):
    # In the union, predeclared tie order is baseline, FP1, Q1, FP2, Q2, ...
    d=np.arange(64)
    result={}
    for k in DEPTH:
        both=np.stack([d[:k],d[:k]+64],1).flatten()
        options=dict(both=both,fp=d[:2*k],q=d[:2*k]+64,local=d[:2*k]+128)
        for key,v in options.items():
            result[key+'_'+str(2*k)]=np.r_[0,1+v]
    return result


def report(values,mask,y):
    ci=bootstrap(y[mask])
    vals={k:v[mask] for k,v in values.items()}
    diffs={k:ci((a-vals['p376'])[:,0]) for k,a in vals.items() if k!='p376'}
    bydepth={}
    for n in DEPTH:
        h=str(2*n)
        bydepth[h]={k:ci((vals['both_'+h]-vals[k+'_'+h])[:,0]) for k in ['fp','q','local']}
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
        means={k:m.mean(0).tolist() for k,m in vals.items()},vs_q=diffs,both_minus=bydepth)


def run(j):
    t0=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    z,meta=inputs(j)
    assert sha==meta['inputs'] and np.array_equal(z['y'],y)
    folds=[z['A'],z['B']]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in folds]==meta['partition']['fold_sha']
    audit=pixels(j,x,q,b,T)
    a,names,checks=estimate(j,x,q,b,T,[pi]+folds,gl,y)
    old=z['stats']
    assert abs(a[:,:,0]-old[:,:,1,50]).mean(0).max()<.001
    assert np.array_equal(names[:,0,0],z['top'][:,0]) and np.array_equal(names[:,1,0],z['top'][:,50])
    fp=old[:,0,0,0,0]<50
    p=old[:,0,1,50,0]<50
    groups=dict(all=np.ones(len(y),bool),both_low=fp&p,only_fp_low=fp&~p,only_q_low=~fp&p)
    plans=masks(names)
    choices={k:select(a,ix) for k,ix in plans.items()}
    unique={}
    for k in DEPTH:
        s='both_'+str(2*k)
        subset=np.sort(names.reshape(len(y),-1)[:,plans[s][1:]-1],axis=1)
        unique[s]=float(1+(np.diff(subset,axis=1)!=0).sum(1).mean())
    results={}
    for label in ('full','held'):
        vals={k:opt[label] for k,opt in choices.items()}
        alt={'p376':a[:,:,0],'base_fp':old[:,:,0,0],'fp_top1':a[:,:,1],'q_top1':a[:,:,65]}
        vals.update({k:v[:,0] if label=='full' else v[:,1:].mean(1) for k,v in alt.items()})
        results[label]={k:report(vals,m,y) for k,m in groups.items()}
        print(j,label,{k:round(v[0],4) for k,v in results[label]['all']['means'].items()
                       if k.startswith('both') or k in alt},flush=True)
    save('patch_name_budget',j,dict(device=t.cuda.get_device_name(),torch=str(t.__version__),
        seed=42,cache=meta['cache'],inputs=sha,partition=meta['partition'],batch=16,depths=DEPTH,
        pixels=audit,checks=checks,report=results,unique=unique,
        code=checksum(Path(__file__)),workers=8,seconds=time.monotonic()-t0,
        metrics=['AP','P','miss200','first_rank','hits200'],peak=t.cuda.max_memory_allocated(),
        labels='all selectors except fixed top1 and baselines use labels; full=oracle, held=opposite half',
        tie='keep Q, then first nomination, FP before Q at equal rank',duplicate='identical scores'))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
