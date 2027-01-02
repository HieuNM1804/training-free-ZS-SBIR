"""Full independent photo scoring. Use source only after ranking."""
from ink_strength_encode import extract,visual,load,paths,Images,VIEWS
from direct_core import init,save,verified,t,np,features,post,interval,labels
from direct_verify import replay
from ranking_depth import measure
from pathlib import Path
import time,itertools


def clean(z,H,P,T):
    n=len(z)
    return t.stack([z[:,0].double()@H.double().T,post(z[:,1].double(),T)@P.T],1)


def check(j,v,T,u,H,P,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def batch(files,idx):
        ds=Images([files[i] for i in idx])
        return t.stack([ds[i] for i in range(len(idx))]).cuda()
    def scores(a,b):
        w=extract(v,batch(q,a))[0][:,1]
        h,_,z,_=visual(v,batch(g,b))
        return clean(w,h,post(z.double(),T),T)
    qi=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    gi=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    r=clean(u[qi,1],H,P,T)
    best=r.argmax(2).flatten().tolist()
    a=t.stack([scores([i],[k])[0,:,0] for i,k in zip(qi,gi)])
    b=scores(qi,gi)
    c=scores(qi[::-1]+qi[:2],best+gi[::-1]+gi)
    d=scores(qi,best+gi)
    e=scores(qi+qi[::-1],gi)
    err=[a-b.diagonal(dim1=0,dim2=2).T,b-r[:,:,gi],b-c[:n,:,2*n:3*n].flip([0,2]),b-c[:n,:,3*n:].flip(0),
         b[:2]-c[n:,:,3*n:],b-d[:,:,2*n:],d-r[:,:,best+gi],b-e[:n],b-e[n:].flip(0)]
    mx=max(float(x.abs().max()) for x in err)
    assert mx<2e-4
    return dict(n=n,max_abs=mx,higher=(r.max(2).values>r[:,:,gi].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def source(files,y,stats,ap):
    groups={}
    for i,f in enumerate(files):
        groups.setdefault((f.parent.name,f.stem.rsplit('-',1)[0]),[]).append(i)
    s,i,k=np.array([(u,i,k) for u,g in enumerate(groups.values()) for i,k in itertools.combinations(g,2)]).T
    assert np.array_equal(y[i],y[k])
    P,C,W,T,A=stats.T
    ok=(P[i]>0)&(P[k]>0)
    conflict=(P[i]-P[k])*(C[i]-C[k])<0
    def test(a,mask):
        take=ok&mask&(a[i]!=a[k])
        if not take.any():return {}
        _,f,g=np.unique(s[take],return_index=True,return_inverse=True)
        x,z=i[take],k[take]
        d=np.sign(a[x]-a[z])
        def avg(b):return np.bincount(g,d*(b[x]-b[z]))/np.bincount(g)
        yy=y[x[f]]
        return dict(n=len(x),sources=len(f),delta=interval(avg(ap),yy),
                 diff=[float(avg(r).mean()) for r in [P,C,W,T,A]])
    return dict(P=test(P,ok),C=test(C,ok),T=test(T,ok),W=test(W,ok),A=test(A,ok),
                conflict_P=test(P,conflict),conflict_C=test(C,conflict),
                P_matched=test(P,abs(C[i]-C[k])<=.05),
                C_matched=test(C,np.maximum(P[i],P[k])<=1.05*np.minimum(P[i],P[k])))


@t.inference_mode()
def run(v,j):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='strength'+j+'.npz'
    hashes[file]=verified((file,'ink_strength_encode'))
    raw=np.load(file)
    u=t.tensor(raw['values'],device=T.device)
    stats=raw['features']
    ck=check(j,v,T,u,H,P)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as o:
        Z=t.tensor(o['q'][:,0],device=T.device)
        Z[o['mass'][:,0]==0]=Q[o['mass'][:,0]==0]
    names,L,Y,pi=labels(j)
    rows={}
    ranks={}
    bases=['fp','p376']
    for i in range(0,len(Y),192):
        sl=slice(i,i+192)
        z=u[sl]
        sc=clean(z.flatten(0,1),H,P,T).view(len(z),len(VIEWS),2,len(L))
        d={k+'_'+view:sc[:,w,r] for r,k in enumerate(bases) for w,view in enumerate(VIEWS)}
        d['two']=((post(Q[sl].double(),T)+post(Z[sl].double(),T))*.5)@P.T
        for k,s in d.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            rows.setdefault(k,[]).append(a)
            if k not in ranks:ranks[k]=t.empty(len(Y),len(L),dtype=t.float32)
            ranks[k][sl]=r
        if i%3840==0:print(j,i,round(time.monotonic()-start,1))
    rows={k:t.cat(a) for k,a in rows.items()}
    a={k:r[:,[int(j)-1,int(j)+1,4,5,11]].numpy() for k,r in rows.items()}
    metrics={k:v.mean(0).tolist() for k,v in a.items()}
    files=paths('sketchy_'+j)[3]
    y=Y.cpu().numpy()
    analysis={}
    c=stats[:,0,1]
    for k in bases:
        r=a[k+'_test']
        orig=a[k+'_orig']
        compare={n:[interval((r-v)[:,i],y) for i in range(5)] for n,v in a.items() if n.startswith(k) or n=='two'}
        low=c<np.median(c)
        assert 0<low.sum()<len(y)
        strata=[dict(n=int(z.sum()),delta=interval((r-orig)[z,0],y[z])) for z in (low,~low)]
        analysis[k]=dict(source=source(files,y,stats[:,0],orig[:,0]),delta=compare,low_high=strata)
        print(j,k,metrics[k+'_orig'][0],metrics[k+'_test'][0],analysis[k]['source']['conflict_P']['delta'])
    kd=replay(j,rows,ranks,L,Y)
    save('ink_strength_grade',j,dict(metrics=metrics,analysis=analysis,kd=kd,median_C=float(np.median(c)),
            seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),
            workers=9,check=ck,inputs=hashes))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(v,j)
    print('DONE')
