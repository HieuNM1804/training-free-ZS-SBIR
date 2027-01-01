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
            hit=(L[ids]==Y[i:i+128,None]).float();cnt=hit.cumsum(1)
            ap=(hit*cnt/ranks).cumsum(1)
            rows.append(t.stack([ap[:,-1]/cnt[:,-1],ap[:,199]/cnt[:,199].clamp_min(1),cnt[:,199]/200],1).cpu())
        del M
        runs.append(t.cat(rows).numpy().astype(float)*100)
        print(j,seed,runs[-1].mean(0),flush=True)
    arr=np.stack(runs);base=arr[0];z=np.load(f'ce_apminimal{j}.npz')
    assert np.array_equal(y,z['y']) and np.allclose(base[:,int(j)-1],z['qg'][:,0],atol=1e-4)
    diff=base-arr[1:].mean(0)
    save('ce_identity',j,dict(columns=['AP','AP200','P200'],original_then_42_to_46=arr.mean(1).tolist(),overlap=overlap,original_minus_changed=[ci(x,y) for x in diff.T]))
init()
for j in '12':run(j)
print('DONE')
