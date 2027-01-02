"""Direct cosine FP plus the contributions of the mutually matched sketch patches."""
from bilateral_bank import t,np,time,select,pixels,paths,check_bank,load_bank
import triton
import triton.language as tl

KEYS=('fp','reciprocal','all_sketch','shift','photo','count')


@triton.jit
def _mutual(A,Mask,B:tl.constexpr):
    p=tl.program_id(0)
    q=p//B
    g=p%B
    i=tl.arange(0,64)
    j=tl.arange(0,64)
    ix=(q*49+i[:,None])*(B*49)+g*49+j[None,:]
    m=tl.load(A+ix,(i[:,None]<49)&(j[None,:]<49),other=-float('inf'))
    r=tl.argmax(m,axis=1,tie_break_left=True)
    c=tl.argmax(m,axis=0,tie_break_left=True)
    ok=(r[:,None]==j[None,:])&(c[None,:]==i[:,None])
    a=tl.max(ok.to(tl.int32),axis=1)
    b=tl.max(ok.to(tl.int32),axis=0)
    tl.store(Mask+p*98+i,a,i<49)
    tl.store(Mask+p*98+49+j,b,j<49)


def block(q,g,audit=False):
    f,x,u,_=q
    h,z,v,_=g
    n,b=len(f),len(h)
    a=x.flatten(0,1)@z.flatten(0,1).T
    assert a.numel()<2**31 and a.is_contiguous()
    mask=t.empty(n,b,98,device=f.device,dtype=t.uint8)
    _mutual[(n*b,)](a,mask,b,num_warps=4)
    sk,ph=mask.split(49,-1)
    if audit:
        sim=a.view(n,49,b,49).transpose(1,2)
        ids=t.arange(49,device=f.device)
        r,c=sim.argmax(-1),sim.argmax(-2)
        assert t.equal(sk.bool(),c.gather(2,r)==ids) and t.equal(ph.bool(),r.gather(2,c)==ids)
        assert (sk.sum(2)>0).all() and t.equal(sk.sum(2),ph.sum(2))
    del a
    ds=((f[:,None]-u).flatten(0,1)@h.T).view(n,49,b).transpose(1,2)
    dg=(f@(h[:,None]-v).flatten(0,1).T).view(n,b,49)
    w=48./49
    fp=f@h.T
    return dict(fp=fp,reciprocal=fp+w*(sk*ds).sum(2),all_sketch=fp+w*ds.sum(2),
                shift=fp+w*(sk.roll(1,2)*ds).sum(2),photo=fp+w*(ph*dg).sum(2),
                count=sk.sum(2,dtype=t.float32))


def scores(q,g):
    n,b=len(q[0]),len(g[0])
    s={k:t.empty(n,b,device=q[0].device) for k in KEYS}
    start=time.monotonic()
    for i in range(0,n,192):
        x=select(q,slice(i,i+192))
        for l in range(0,b,1024):
            y=select(g,slice(l,l+1024))
            a=block(x,y,i==l==0)
            for k in KEYS:s[k][i:i+192,l:l+1024]=a[k]
        if i in (0,192) or (i//192)%12==0 or i+192>=n:
            t.cuda.synchronize()
            print('full gallery',min(i+192,n),n,round(time.monotonic()-start,1),flush=True)
    original=q[0]@g[0].T
    err=float((s['fp']-original).abs().max())
    assert err<2.e-5
    s['fp']=original
    assert all(t.isfinite(a).all() for a in s.values()) and 1<=s['count'].min()<=s['count'].max()<=49
    return s,err


def verify(j,m,q,g,n=8):
    _,photos,_,sketches,_=paths('sketchy_'+j)
    ids=np.linspace(0,len(sketches)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(photos)-1,n,dtype=int)+9)%len(photos)).tolist()
    def calc(ii,gg):
        a=pixels(m,sketches,ii)
        b=pixels(m,photos,gg)
        return t.stack(list(block(a,b,True).values()),1)
    def cached(ii,gg):
        return t.stack(list(block(select(q,ii),select(g,gg),True).values()),1)
    high=(q[0][ids]@g[0].T).argmax(1).tolist()
    a=t.stack([calc([i],[h])[0,:,0] for i,h in zip(ids,ig)])
    pair=calc(ids,ig)
    c=calc(ids[::-1]+ids[:3],high+ig[::-1]+ig)
    d=calc(ids,high+ig)
    e=calc(ids[::-1]+ids,ig)
    errors=[a-pair.diagonal(dim1=0,dim2=2).T,pair-c[:n,:,n:2*n].flip([0,2]),
            pair-c[:n,:,2*n:].flip(0),pair[:3]-c[n:,:,2*n:],pair-d[:,:,n:],d-cached(ids,high+ig),
            pair-e[n:],pair-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    print('pixel check',mx.tolist(),flush=True)
    assert float(mx.max())<2.e-4,mx
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),higher=(d[:,:,:n].amax(2)>pair.diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
                pairs=n,tol=2.e-4,ids=[ids,ig,high])
