"""Diagnostic only. Fix scores, select on one gallery, evaluate on another."""
from ce_read import *

def index(G,T,k):
    ix=context(G,k)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./k)
    M=W@post(G,T)
    M.square_()
    return M.div_(M.sum(1,keepdim=True))

def observe(q,source,dest,L,y,j,k):
    s=q@source.T
    top=s.topk(k,1).indices
    u=t.zeros_like(s).scatter_(1,top,1/k)
    w=(q*(u@source)).argmax(1)
    wt=q.gather(1,w[:,None]);rank=1+(q>wt).sum(1)
    if source is not dest:s=q@dest.T
    def grade(score):
        length=len(L) if j=='1' else k
        ids=score.argsort(dim=-1,descending=True,stable=True)[:,:length]
        hit=(L[ids]==y[:,None]).float();cnt=hit.cumsum(1)
        ap=(hit*cnt/t.arange(1,length+1,device=q.device)).sum(1)*100/cnt[:,-1].clamp_min(1)
        return cnt[:,k-1]*(100/k),ap
    p,a=grade(s);_,removed=grade(s-wt*dest.T[w])
    return t.stack([w,rank,p,a,removed],1).cpu().numpy().astype(float)

def collect(q,T,S,D,L,Y,j,k):
    return np.concatenate([observe(post(q[i:i+128],T),S,D,L,Y[i:i+128],j,k) for i in range(0,len(q),128)])

def summarize(data,y):
    w,rank,p,a,r=data.T
    x=np.log2(rank);delta=r-a
    miss=p<10;hit=p>=90
    _,c=np.unique(y,return_inverse=True)
    _,pair=np.unique(np.stack([c,w],1),axis=0,return_inverse=True)
    overlap=np.intersect1d(pair[miss],pair[hit]);both=np.isin(pair,overlap)
    out={'extremes':[int(miss.sum()),int(hit.sum()),int(len(overlap)),int((miss&both).sum()),int((hit&both).sum())]}
    n=int(c.max()+1)
    weights=np.random.default_rng(42).multinomial(n,np.ones(n)/n,10000)
    for label,groups in [('raw',np.zeros(len(c),dtype=int)),('class',c),('pair',pair)]:
        count=np.bincount(groups)
        def center(v):return v-(np.bincount(groups,weights=v)/count)[groups]
        xc=center(x)
        varies=np.bincount(groups,weights=xc**2)>1e-10
        ok=varies[groups]
        den=np.bincount(c,weights=xc*xc)
        def slope(v):
            if label=='raw':
                sums=np.stack([np.bincount(c,weights=t0) for t0 in (np.ones_like(x),x,v,x*x,x*v)],1)
                N,X,Z,XX,XZ=(weights@sums).T
                draws=(XZ-X*Z/N)/(XX-X*X/N)
            else:
                num=np.bincount(c,weights=xc*center(v))
                draws=(weights@num)/(weights@den)
            v0=xc@center(v)/(xc@xc)
            return np.round([v0,*np.quantile(draws,[.025,.975])],5).tolist()
        out[label]=[int(ok.sum()),int(varies.sum()),int((den>1e-10).sum()),slope(p),slope(delta)]
    return out

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    a,b=np.array_split(np.random.default_rng(42).permutation(len(G)),2)
    assert len(np.intersect1d(a,b))==0 and len(a)+len(b)==len(G)
    M=index(G,T,200)
    L,Y=target(j);y=Y.cpu().numpy()
    full=collect(Q,T,M,M,L,Y,j,200)
    del M
    ref=np.load('ce_apdominant'+j+'.npz')
    assert np.array_equal(y,ref['y'])
    assert np.allclose(full[:,2],ref['all'][:,2])
    for col,k in [(3,'all'),(4,'rest')]:assert np.allclose(full[:,col],ref[k][:,0],atol=1e-4)
    ma=index(G[a],T,100);mb=index(G[b],T,100)
    ab=collect(Q,T,ma,mb,L[b],Y,j,100)
    ba=collect(Q,T,mb,ma,L[a],Y,j,100)
    out={k:summarize(v,y) for k,v in [('full',full),('ab',ab),('ba',ba)]}
    np.savez_compressed('ce_matched_local'+j+'.npz',y=y,full=full,ab=ab,ba=ba)
    out['sha']=digest('ce_matched_local'+j+'.npz')
    save('ce_matched',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
