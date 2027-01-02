"""Can the unmodified full FP nominate a missing name without helping distractors?"""
import time
from direct_core import features,post,labels,init,save,t,np,verified,interval
from direct_verify import pixels,replay
from location_test import nominate,uplift
from template_retention import report
from gallery import load
from error_triad import tags
from ranking_depth import measure
from inversion_change import groups
from proposal_grade import oracle_name


def accept(q,f):
    cap=nominate(q)[0][:,-1:]
    mask=f>=nominate(f)[0][:,-1:]
    return mask&(q<cap)


def masks(q,f):
    a=accept(q,f)
    count=a.sum(1,keepdim=True)
    one=t.zeros_like(a).scatter_(1,f.masked_fill(~a,-1).argmax(1,keepdim=True),True)&a
    weak=q<nominate(q)[0][:,-1:]
    ids=t.where(weak)[1].reshape(len(q),-1)
    perm=t.tensor(np.random.default_rng(42).permutation(ids.size(1)),device=q.device)
    shuffle=t.zeros_like(a).scatter_(1,ids[:,perm],a.gather(1,ids))
    order=q.argsort(dim=1,descending=True,stable=True)[:,32:64]
    keep=t.zeros_like(a).scatter_(1,order,t.arange(32,device=q.device)[None]<count)
    for k in (keep,shuffle):
        assert t.equal(k.sum(1,keepdim=True),count) and not (k&~weak).any()
    return dict(test=a,one=one,shuffle=shuffle,order=keep)


def verify(j,v,Q,F,T,P,pack):
    def check(x,y):
        q,f,p=[post(z.double(),T) for z in (x[1],x[0],y[2])]
        return uplift(q,p,nominate(p),dict(test=accept(q,f)))[1]['test']
    def scores(idx):
        q,f=[post(z[idx].double(),T) for z in (Q,F)]
        return uplift(q,P,pack,dict(test=accept(q,f)))[1]['test']
    ck=pixels(j,v,check,scores)
    # Re-run changed pairs as singletons and in different batches, including the largest gain.
    from fill_choice_encode import Images,visual,paths
    _,g,_,s,_=paths('sketchy_'+j)
    def read(files,idx):
        ds=Images([files[i] for i in idx])
        return visual(v,t.stack([ds[i] for i in range(len(idx))]).cuda())
    idx=np.linspace(0,len(Q)-1,20,dtype=int).tolist()
    ref=scores(idx)
    gain=ref-post(Q[idx].double(),T)@P.T
    chosen=gain.argmax(1).tolist()
    best=ref.argmax(1).tolist()
    a=t.stack([check(read(s,[i]),read(g,[k]))[0,0] for i,k in zip(idx,chosen)])
    b=check(read(s,idx[::-1]+idx[:4]),read(g,best+chosen+chosen[::-1]))
    n=len(idx)
    errs=[a-ref[:,chosen].diag(),a-b[:n,n:2*n].flip(0).diag(),b[:n].flip(0)-ref[:,best+chosen+chosen[::-1]]]
    ck.update(changed=int((gain.amax(1)>0).sum()),extra=n,extra_err=[float(z.abs().max()) for z in errs])
    assert max(ck['extra_err'])<2e-4 and ck['changed']>0
    return ck


def ap(s,L,Y,col):
    return measure(s,L,Y,False)[0][:,col]


def credit(base,final,x,u,y):
    a=(x-base+final-u)*.5
    b=(u-base+final-x)*.5
    assert np.max(abs(a+b-final+base))<1e-8
    return dict(first=interval(a,y),second=interval(b,y),first_only=interval(x-base,y),second_only=interval(u-base,y))


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    pack=nominate(P)
    file='open'+j+'.npz'
    sha[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    check=verify(j,v,Q,F,T,P,pack)
    print(j,'verified',check)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    rows,ranks={},{}
    stored={}
    for i in range(0,len(Y),96):
        sl=slice(i,i+96)
        q,f,z=[post(w[sl].double(),T) for w in (Q,F,Z)]
        m=masks(q,f)
        for k,r in m.items():
            if k not in stored:stored[k]=t.empty(len(Q),len(T),device=T.device,dtype=t.bool)
            stored[k][sl]=r
        base,d=uplift(q,P,pack,m)
        full=f@P.T
        d.update(fp=F[sl]@H.T,p376=base,two=((q+z)*.5)@P.T,full=full,mean=(base+full)*.5)
        for k,s in d.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Y),len(P),dtype=t.float32)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
        if i%3840==0:print(j,'scoring',i,round(time.monotonic()-start,2))
    out=report(j,names,rows,L,Y,check,sha)
    print(j,'frozen',{k:round(r[0],3) for k,r in out['metrics'].items()})
    rows={k:t.cat(r) for k,r in rows.items()}
    ids,sha['mapping']=tags(names,T.device)
    y=Y.cpu().numpy()
    ix=t.arange(len(Y),device=T.device)
    valid=ids[Y]>=0
    target=ids[Y].clamp_min(0)
    matched={k:(valid&r[ix,target]).cpu().numpy() for k,r in stored.items()}
    out['lists']={k:dict(recovered=int(matched[k].sum()),size=float(z.double().sum(1).mean())) for k,z in stored.items()}
    stats=[]
    for i in range(0,len(Y),96):
        sl=slice(i,i+96)
        q=post(Q[sl].double(),T)
        mask=stored['test'][sl]
        without=mask.scatter(1,target[sl,None],False)
        without=t.where(valid[sl,None],without,mask)
        base,r=uplift(q,P,pack,dict(test=mask,other=without))
        base,real,other=[a[:,pi] for a in (base,r['test'],r['other'])]
        allowed=valid[sl]&(q.gather(1,target[sl,None])<nominate(q)[0][:,-1:]).flatten()
        truth=oracle_name(q,P,base,ids,Y[sl],pack[0][:,-1],pi)['cap']
        good=t.where(t.from_numpy(matched['test'][sl]).cuda()[:,None],truth,base)
        assert float((t.maximum(good,other)-real).abs().max())<1e-10
        pos=Y[sl,None]==L[None]
        inc=real>base
        scored=[ap(s,L,Y[sl],col) for s in (t.where(pos,real,base),t.where(pos,base,real),good,other,truth)]
        freq=[(100.*(inc&z).sum(1).double()/z.sum(1)).cpu() for z in (pos,~pos)]
        stats.append(t.stack([*scored,*freq,allowed.cpu().double()],1))
    po,ne,good,other,truth,pp,pn,a=t.cat(stats).numpy().T
    base,real=[rows[k][:,col].numpy() for k in ['p376','test']]
    out['photos']=credit(base,real,po,ne,y)
    out['words']=credit(base,real,good,other,y)
    out['changed']=[interval(z,y) for z in (pp,pn)]
    first,covered=matched['one'],matched['test']
    case=dict(first=first,rest=covered&~first,miss=a.astype(bool)&~covered,strong=valid.cpu().numpy()&~a.astype(bool),
              unknown=~valid.cpu().numpy())
    assert np.all(sum(case.values())==1)
    out['cases']={k:dict(n=int(b.sum()),oracle=interval((truth-base)*b,y),actual=interval((real-base)*b,y))
                  for k,b in case.items()}
    assert np.allclose(good-base,(truth-base)*covered)
    out['oracle']=interval(truth-base,y)
    print(j,'credit',out['photos'],out['words'],out['lists'])
    out['inversions']=groups(j,names,rows,ranks,Y,L,P,Q,H,B,pi,T,['p376','two','test','order','mean'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(seconds=time.monotonic()-start,workers=9,peak=t.cuda.max_memory_allocated())
    save('fp_admission',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
