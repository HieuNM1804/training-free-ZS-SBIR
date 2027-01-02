"""Score a single FP displacement by its best regularized sketch-patch reconstruction."""
from write_covariance import *
from ce_readouts import encode


def rotate(f,a):
    e=t.zeros_like(f)
    e[:,0]=1
    v=F.normalize(f-e,dim=1)[:,None]
    def mirror(z):
        return z-2*(z*v).sum(2,True)*v
    u=mirror(a)
    p=t.tensor(np.r_[0,1+np.random.default_rng(42).permutation(511)],device=u.device)
    b=mirror(u.index_select(2,p))
    assert (a@a.mT-b@b.mT).abs().max()<2.e-6 and (b@f[:,:,None]).abs().max()<2.e-5
    return b


def correction(f,x,h):
    # If L L^T = XX^T + I/511, the improvement in squared distance is ||L^-1 X d||^2.
    # Split for bounded memory, accumulating each projected distance over all 49 coordinates.
    result=t.empty(len(f),len(h),device=f.device)
    eye=t.eye(49,device=f.device,dtype=t.float64)/511
    for i in range(0,len(f),256):
        a=x[i:i+256].double()
        L=t.linalg.cholesky(a@a.mT+eye)
        b=t.linalg.solve_triangular(L,a,upper=False).float()
        origin=b@f[i:i+256,:,None]
        for k in range(0,len(h),4096):
            z=h[k:k+4096]
            p=(b.flatten(0,1)@z.T).view(len(b),49,-1)
            result[i:i+len(b),k:k+len(z)]=p.sub_(origin).square_().sum(1)
    return result/2


def score(q,g,Q,B,T):
    f,x,z=q
    h,y,_=g
    fp=f@h.T
    s={'sketch':fp+correction(f,x,h),'value':fp+correction(f,z,h),
       'rotated':fp+correction(f,rotate(f,x),h),'photo':fp+correction(h,y,f).T}
    p=post(B.double(),T)
    s['p376']=t.cat([post(u.double(),T)@p.T for u in Q.split(256)])
    return s


def direct(f,a,h):
    u,v,b=f.double(),h.double(),a.double()
    z=(v-u)[:,:,None]
    reg=t.eye(49,device=b.device,dtype=b.dtype)/511
    w=t.linalg.solve(b@b.mT+reg,b@z)
    return 1.-((z-b.mT@w).square().sum((1,2))+w.square().sum((1,2))/511)/2


def verify(j,m,s,T,q,g,n=8):
    _,photos,_,sketches,_=paths('sketchy_'+j)
    def read(ds,ids):
        d=Images([ds[i] for i in ids])
        rgb=t.stack([d[i] for i in range(len(d))]).cuda()
        F0,Q,B,_=encode(m.v,(rgb.permute(0,3,1,2).contiguous().float()/255-m.mu)/m.sd)
        v=desc(pieces(m,rgb))
        assert float((F0-v[0]).abs().max())<2.e-4
        return (F0,Q,B,v)
    def calc(a,b):
        f,Q,_,v=read(sketches,a)
        h,_,B,w=read(photos,b)
        r=score(v,w,Q,B,T)
        r['fp']=f@h.T
        return t.stack([r[k].double() for k in s],1)
    iq=np.linspace(0,len(sketches)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(photos)-1,n,dtype=int)+9)%len(photos)).tolist()
    ref=t.stack([v[iq].double() for v in s.values()],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    a=t.stack([calc([u],[v])[0,:,0] for u,v in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    dif=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
         b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
         b-e[n:],b-e[:n].flip(0)]
    err=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in dif]).amax(0)
    f,x,z=subset(q,iq)
    h,y,_=subset(g,ig)
    sol={'sketch':direct(f,x,h),'value':direct(f,z,h),'rotated':direct(f,rotate(f,x),h),
         'photo':direct(h,y,f)}
    gap={k:float(abs(v-s[k][iq,ig]).amax()) for k,v in sol.items()}
    assert max(float(err.max()),max(gap.values()))<2.e-4,(err,gap)
    return dict(max_abs=dict(zip(s,err.tolist())),explicit_ridge=gap,pairs=n,tol=2.e-4,
                higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prior=earlier(j,sha,'write_covariance')
    q,g=load_pair(j,sha,f,h)
    T=T.double()
    s={'fp':f@h.T,**score(q,g,Q,B,T)}
    assert all(t.isfinite(v).all() for v in s.values())
    ck=verify(j,m,s,T,q,g)
    print(j,'check',ck,flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    s.clear()
    for k in ('fp','p376'):
        assert abs(np.subtract(metrics[k],prior['metrics'][k])).max()<1.e-6
    y=Y.cpu().numpy()
    vs={k:deltas(v-maps['fp'],y) for k,v in maps.items() if k!='fp'}
    compare={k:deltas(maps['sketch']-v,y) for k,v in maps.items() if k!='sketch'}
    bounds={k:interval(np.maximum(maps[k][:,0]-maps['fp'][:,0],0),y) for k in ('sketch','value','photo')}
    print(j,'vs fp',{k:v[0] for k,v in vs.items()},'selector',bounds,flush=True)
    record('sketch_reconstruction',j,sha,ck,metrics,rows,ranks,L,Y,start,vs_fp=vs,
           sketch_minus=compare,oracle_vs_fp=bounds,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
