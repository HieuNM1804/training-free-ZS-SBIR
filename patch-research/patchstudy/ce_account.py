"""Label-assisted diagnostic only. Never use the permutations for inference."""
from ce_read import *

def exchange(N,L,seed):
    rng=np.random.default_rng(seed)
    a=L.cpu().numpy();p=np.arange(len(a))
    for c in np.unique(a):
        g=np.flatnonzero(a==c);p[g]=rng.permutation(g)
    p=t.as_tensor(p,device=N.device);i=t.arange(len(a),device=N.device)[:,None]
    J=p[N];J=t.where(J==i,p[:,None],J)
    assert not (J==i).any() and (J.sort(1).values.diff(dim=1)>0).all()
    assert t.equal(L[N],L[J])
    return J

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    N=context(G);P=post(G,T);L,Y=target(j);y=Y.cpu().numpy()
    ranks=t.arange(1,len(G)+1,device=G.device)
    runs=[];overlap=[]
    for seed in [None,42,43,44,45,46]:
        idx=N if seed is None else exchange(N,L,seed)
        W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,idx,1/200)
        overlap.append(float(W.gather(1,N).sum(1).mean()))
        M=W@P;del W
        M.square_();M.div_(M.sum(1,keepdim=True))
        rows=[]
        for i in range(0,len(Q),128):
            s=post(Q[i:i+128],T)@M.T
            ids=s.argsort(dim=1,descending=True,stable=True)
            hit=L[ids]==Y[i:i+128,None];cnt=hit.float().cumsum(1)
            n=cnt[:,-1:];precision=cnt/ranks
            early=(cnt<=n//2)&hit;late=hit&~early
            e=(early*precision).sum(1)*100/n[:,0]
            l=(late*precision).sum(1)*100/n[:,0]
            same=(L[None,:]==Y[i:i+128,None])
            gap=(s*same).sum(1)/n[:,0]-(s*~same).sum(1)/(len(G)-n[:,0])
            rows.append(t.stack([1000*gap,e,l,l-e,e+l],1).cpu())
        del M
        runs.append(t.cat(rows).numpy().astype(float))
        print(j,seed,runs[-1].mean(0),flush=True)
    arr=np.stack(runs);diff=arr[0]-arr[1:].mean(0)
    ref=np.asarray(json.loads(Path(f'ce_identity_{j}.json').read_text())['original_then_42_to_46'])[:,0]
    err=float(abs(ref-arr[:,:,4].mean(1)).max());assert err<1e-4,err
    assert np.max(abs(diff[:,1]+diff[:,2]-diff[:,4]))<0.0001
    save('ce_account',j,dict(columns=['gap_x1000','early','late','late_minus_early','full'],original_then_42_to_46=arr.mean(1).tolist(),max_error=err,original_minus_changed=[ci(x,y) for x in diff.T]))
init()
for j in '12':run(j)
print('DONE')
