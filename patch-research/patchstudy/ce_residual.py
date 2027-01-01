"""Post hoc, label-assisted test. A and B are diagnostics, never ranking scores."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    N=context(G); P=post(G,T);L,Y=target(j)
    n=t.bincount(L); nf=n.float()[:,None]
    one=t.nn.functional.one_hot(L.long()).float()
    avg=(one.T@P)/nf
    nq=t.bincount(Y).float()[:,None]
    sums=t.zeros_like(avg)
    for i in range(0,len(Q),128):
        b=slice(i,i+128)
        sums+=t.nn.functional.one_hot(Y[b].long(),len(n)).float().T@post(Q[b],T)
    contrast=sums/nq-(sums.sum(0)-sums)/(len(Y)-nq)
    runs=[]
    for seed in [None,42,43,44,45,46]:
        idx=N if seed is None else exchange(N,L,seed)
        W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,idx,1/200)
        C=W@one
        if seed is None: original=C
        else: assert (C-original).abs().max()<1e-5
        M=W@P;del W
        rows=[]
        for i in range(0,len(G),128):
            b=slice(i,i+128); c=L[b];z=P[b]-avg[c]
            f=C[b].gather(1,c[:,None])
            corrected=M[b]-C[b]@avg+f*z/(nf[c]-1)
            rows.append(t.stack([(z*corrected).sum(1),(M[b]*contrast[c]).sum(1)],1).cpu())
        del M
        runs.append(t.cat(rows).numpy().astype(float))
        print(j,seed,runs[-1].mean(0),flush=True)
    a=np.stack(runs);diff=a[0]-a[1:].mean(0)
    save('ce_residual',j,dict(columns=['A','B'],original_then_42_to_46=a.mean(1).tolist(),original_minus_changed=[ci(x,L.cpu().numpy()) for x in diff.T]))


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

init()
for j in '12':run(j)
print('DONE')
