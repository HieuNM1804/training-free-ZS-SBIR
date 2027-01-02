"""Match projection rank with controls for intensity, position and orientation."""
from pair_language import *


def spaces(m):
    banks={}
    for k,g in (('white',255),('black',0),('gray',128)):
        banks[k]=tokens(m,t.full((1,224,224,3),g,device='cuda',dtype=t.uint8))[0]
    u=np.random.default_rng(42).integers(0,256,(1,224,224,3),dtype=np.uint8)
    banks['noise']=tokens(m,t.as_tensor(u,device='cuda'))[0]
    pos=m.v.positional_embedding
    x=m.v.ln_pre(t.cat([m.v.class_embedding[None],t.zeros_like(pos[1:])])+pos)[:,None]
    for block in m.L[:11]:x=block(x)
    a,v=m.read(x)
    banks['position']=t.cat([m.message(m.pool(a,v))[:,None],m.message(v)],1)[0]
    bases={}
    sv={}
    for k,X in banks.items():
        _,s,V=t.linalg.svd(X.double(),full_matrices=False)
        assert V.shape==(50,512) and s[-1]>s[0]*1.e-7
        assert (X.double()-X.double()@V.T@V).abs().max()<1.e-11
        bases[k]=V
        sv[k]=[float(s[0]),float(s[-1])]
    p=t.tensor(np.random.default_rng(42).permutation(512),device='cuda')
    bases['permuted']=bases['white'][:,p]
    overlap={i:{j:float((x@y.T).square().sum()/50) for j,y in bases.items()} for i,x in bases.items()}
    return bases,dict(sv_extremes=sv,overlap=overlap)


def score(f,Q,v,h,B,T,bases):
    out={'fp':f@h.T}
    for k,V in bases.items():
        out[k]=out['fp'].double().addmm_(f.double()@V.T,(h.double()@V.T).T,alpha=-1)
    p=post(B.double(),T)
    out['p376']=t.cat([post(x.double(),T)@p.T for x in Q.split(256)])
    return out


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prior=earlier(j,sha,'canvas_source')
    bases,extra=spaces(m)
    T=T.double()
    s=score(f,Q,None,h,B,T,bases)
    ck=shots(j,m,lambda *a:score(*a,spaces(m)[0]),s,T)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    s.clear()
    for k,r in [('fp','fp'),('p376','p376'),('white','both')]:
        assert abs(np.subtract(metrics[k],prior['metrics'][r])).max()<1.e-6
    y=Y.cpu().numpy()
    vs={k:deltas(x-maps['fp'],y) for k,x in maps.items() if k!='fp'}
    cmp={k:deltas(maps['white']-x,y) for k,x in maps.items() if k!='white'}
    print(j,'white minus controls',{k:x[0] for k,x in cmp.items()},flush=True)
    record('canvas_controls',j,sha,ck,metrics,rows,ranks,L,Y,start,vs_fp=vs,
           white_minus=cmp,bootstrap_by_class=10000,**extra)


if __name__=='__main__':main(run)
