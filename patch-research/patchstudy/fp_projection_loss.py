"""Separate null-space feature loss from singular scaling in the FP readout."""
from pair_language import *
from pre_fp_encode import pre
import torch.nn.functional as F


def projection(m):
    W=m.v.proj.double()
    assert W.shape==(768,512)
    U,R=t.linalg.qr(W,mode='complete')
    keep,N=U[:,:512],U[:,512:]
    scale=W.norm()/512**.5
    orth=float((W.T@N).abs().max())
    sv=t.linalg.svdvals(W)
    assert orth<1.e-11 and sv.min()>1.e-8
    rng=np.random.default_rng(42)
    random=t.linalg.qr(t.tensor(rng.standard_normal((768,256)),device=W.device),mode='reduced')[0]
    return (W,keep,N,random,scale),dict(sv_min=float(sv.min()),sv_max=float(sv.max()),
         scale=float(scale),orthogonal_error=orth,random_overlap=float((N.T@random).square().sum()/256))


def code(z,bank):
    W,K,N,R,s=bank
    x=z.double()
    y=x@W
    kept=x@K
    dropped=x@N
    assert (x-kept@K.T-dropped@N.T).abs().max()<1.e-9
    energy=dropped.square().sum(1)/x.square().sum(1)
    vec=dict(complete=t.cat([y,s*dropped],1),random=t.cat([y,s*(x@R)],1),pre=x,
             null=dropped,flat=kept)
    return {k:F.normalize(v,dim=1) for k,v in vec.items()},energy


def score(q,g,f,h,Q,B,T,bank):
    a,u=code(q,bank)
    b,v=code(g,bank)
    out=dict(fp=f@h.T)
    out.update({k:x@b[k].T for k,x in a.items()})
    p=post(B.double(),T)
    out['p376']=t.cat([post(x.double(),T)@p.T for x in Q.split(256)])
    return out,(u,v)


def check(j,m,s,T,n=8):
    _,photos,_,sketches,_=paths('sketchy_'+j)
    def read(ds,ids):
        d=Images([ds[i] for i in ids])
        rgb=t.stack([d[i] for i in range(len(d))]).cuda()
        F0,Q,B,_=encode(m.v,(rgb.permute(0,3,1,2).contiguous().float()/255-m.mu)/m.sd)
        fp,x=pre(m,rgb)
        assert float((F0-fp).abs().max())<2.e-4
        return x,F0,Q,B
    def calc(a,b):
        q,f,Q,_=read(sketches,a)
        g,h,_,B=read(photos,b)
        r=score(q,g,f,h,Q,B,T,projection(m)[0])[0]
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
    assert float(err.max())<2.e-4,err
    return dict(max_abs=dict(zip(s,err.tolist())),pairs=n,tol=2.e-4,
                higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def inside(j,sha):
    info=earlier(j,sha,'pre_fp_encode')['checked']
    def get(k):
        name='pre_fp_'+k+j+'.npy'
        sha[name]=verified((name,'pre_fp_encode'))
        assert sha[name]==info[k]['sha'] and info[k]['source']==sha[('ce_tokens' if k=='q' else 'photo')+j+'.npy']
        return t.tensor(np.load(name),device='cuda')
    return get('q'),get('g')


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'write_covariance')
    q,g=inside(j,sha)
    bank,info=projection(m)
    T=T.double()
    s,energies=score(q,g,f,h,Q,B,T,bank)
    ck=check(j,m,s,T)
    print(j,info,ck['max_abs'],flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    s.clear()
    for k in ('fp','p376'):assert abs(np.subtract(metrics[k],old['metrics'][k])).max()<1.e-6
    y=Y.cpu().numpy()
    gl=paths('sketchy_'+j)[2].numpy()
    energy={k:interval(z.cpu().numpy()*100,c) for k,z,c in zip(['sketch','photo'],energies,[y,gl])}
    vs={k:deltas(v-maps['fp'],y) for k,v in maps.items() if k!='fp'}
    ctrl={k:deltas(maps['complete']-v,y) for k,v in maps.items() if k!='complete'}
    bounds={k:interval(np.maximum(maps[k][:,0]-maps['fp'][:,0],0),y) for k in maps}
    a=maps['fp'][:,2]>0
    b=maps['p376'][:,2]>0
    groups={}
    for label,z in [('fp_only',~a&b),('p376_only',a&~b),('both_miss',a&b),
                    ('both_under50',(maps['fp'][:,0]<50)&(maps['p376'][:,0]<50))]:
        groups[label]=dict(n=int(z.sum()),metrics={k:v[z].mean(0).tolist() for k,v in maps.items()})
    print(j,'energy',energy,'gain',vs['complete'][0],ctrl['random'][0],flush=True)
    record('fp_projection_loss',j,sha,ck,metrics,rows,ranks,L,Y,start,projection=info,
        vs_fp=vs,complete_minus=ctrl,oracle_vs_fp=bounds,groups=groups,null_pct=energy,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
