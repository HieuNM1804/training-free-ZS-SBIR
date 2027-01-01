"""Rival generation and diagnostic headroom. The pairing functions take no labels."""
from ce_matched import index
from ce_eval import *

def dominant(q,M,k):
    scores=q@M.T
    weights=t.zeros_like(scores).scatter_(1,scores.topk(k,1).indices,1./k)
    return (q*(weights@M)).argmax(1)

def candidates(q,M,word,k):
    s=q@M.T
    # Recompute in FP32. Avoid cancellation from subtracting the dominant term.
    alt=q.clone().scatter_(1,word[:,None],0.)@M.T
    order=s.argsort(dim=1,descending=True,stable=True)
    initial=order[:,:k]
    other=alt.argsort(dim=1,descending=True,stable=True)[:,:k]
    pos=t.empty_like(order)
    pos.scatter_(1,order,t.arange(order.size(1),device=q.device).expand_as(order))
    entering=pos.gather(1,other)>=k
    retained=t.zeros_like(s,dtype=t.bool).scatter_(1,other,True).gather(1,initial)
    assert t.equal(entering.sum(1),(~retained).sum(1))
    row,old=(~retained).nonzero(as_tuple=True)
    new=pos.gather(1,other)[entering]
    a=order[row,old]
    b=order[row,new]
    assert (s[row,a]>=s[row,b]).all() and (alt[row,b]>=alt[row,a]).all()
    return order,row,old,new

def swap(order,row,left,right,flag):
    result=order.clone()
    r,l,u=row[flag],left[flag],right[flag]
    result[r,l]=order[r,u]
    result[r,u]=order[r,l]
    return result

def grade_order(order,L,y,j,k):
    cut=len(L) if j=='1' else k
    hit=(L[order[:,:cut]]==y[:,None]).float()
    cnt=hit.cumsum(1)
    ranks=t.arange(1,cut+1,device=order.device)
    ap=(hit*cnt/ranks).sum(1)*100/cnt[:,-1].clamp_min(1)
    pk=k//2 if j=='1' else k
    return t.stack([ap,cnt[:,pk-1]*(100/pk),cnt[:,k-1]*(100/k)],1)

def panels(G,T):
    n=len(G)
    a,b=np.array_split(np.random.default_rng(42).permutation(n),2)
    assert not np.intersect1d(a,b).size
    yield 'full',np.arange(n),None,200
    yield 'ab',b,a,100
    yield 'ba',a,b,100

def panel(G,T,Q,ids,src,k):
    # Select w using only the first half, never retrieve images from it.
    if src is not None:
        ref=index(G[src],T,k)
        words=t.cat([dominant(post(q,T),ref,k) for q in Q.split(128)])
        del ref
    M=index(G[ids],T,k)
    if src is None:
        words=t.cat([dominant(post(q,T),M,k) for q in Q.split(128)])
    return M,words

def diagnostic(order,row,left,right,L,y,j,k):
    inc=L[order[row,left]]==y[row]
    opp=L[order[row,right]]==y[row]
    repair=opp&~inc
    harm=inc&~opp
    baseline=grade_order(order,L,y,j,k)
    ideal=grade_order(swap(order,row,left,right,repair),L,y,j,k)
    uncond=grade_order(swap(order,row,left,right,t.ones_like(harm)),L,y,j,k)
    def count(mask):
        return t.zeros(len(order),device=y.device).scatter_add_(0,row,mask.float())
    good=count(repair)
    bad=count(harm)
    assert (ideal[:,2]-baseline[:,2]-good*(100/k)).abs().amax()<1e-4
    assert (uncond[:,2]-baseline[:,2]-(good-bad)*(100/k)).abs().amax()<1e-4
    if j=='1':assert (ideal[:,0]-baseline[:,0]).min()>-1e-4
    return t.stack([baseline[:,0],ideal[:,0],uncond[:,0],good,bad,count(t.ones_like(harm)),baseline[:,2],ideal[:,2]],1).cpu()

@t.inference_mode()
def study(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    base=np.load(f'ce_apminimal{j}.npz')
    assert np.array_equal(base['y'],Y.cpu().numpy())
    out={}
    for name,ids,src,k in panels(G,T):
        M,words=panel(G,T,Q,ids,src,k)
        d=[]
        for i in range(0,len(Q),128):
            b=slice(i,i+128)
            pair=candidates(post(Q[b],T),M,words[b],k)
            d.append(diagnostic(*pair,L[ids],Y[b],j,k))
        del M
        v=t.cat(d).numpy().astype(float)
        if name=='full':
            assert np.allclose(v[:,0],base['qg'][:,0],atol=1e-4)
        path=f'ce_rivals_local_{name}{j}.npz'
        np.savez_compressed(path,x=v,w=words.cpu().numpy(),y=Y.cpu().numpy())
        out[name]=dict(means=v.mean(0).tolist(),totals=v[:,3:6].sum(0).tolist(),
                       queries=(v[:,3:6]>0).sum(0).tolist(),sha=digest(path))
        print('processed',j,name,flush=True)
    out['columns']=['base_ap','ideal_hit_ap','swap_all_ap','repair','harm','pairs','base_precision','ideal_precision']
    save('ce_rivals',j,out)
if __name__=='__main__':
    init()
    for j in '12':study(j)
    print('DONE')
