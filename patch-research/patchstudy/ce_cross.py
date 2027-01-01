"""One photo and its held-out neighborhood predict a word independently."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    ix=context(G)
    P=post(B,T)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    M=W@P
    del W
    rows={};mask=[]
    perm=t.randperm(len(G),device=G.device)
    for name in ['direct','square','cross','permute']:
        if name=='direct': R=P.square()
        if name=='square': R=M.square()
        if name=='cross': R=P*M
        if name=='permute':
            R=t.empty_like(P)
            for i in range(0,len(G),256):R[i:i+256]=P[perm[i:i+256]]*M[i:i+256]
        R.div_(R.sum(1,keepdim=True))
        assert t.isfinite(R.sum())
        for i in range(0,len(Q),128):
            b=slice(i,i+128)
            if name=='direct':
                seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
                mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
            s=post(Q[b],T)@R.T
            rows.setdefault(name,[]).append(metric(s,L,Y[b],j).cpu())
        del R
    d=evaluate(j,rows,'cross')
    y=Y.cpu().numpy();a=np.load(f'ce_apagreement{j}.npz')
    assert np.array_equal(y,a['y']) and np.allclose(d['square'],a['power'],atol=1e-4)
    out=results(d,t.cat(mask).numpy())
    for k in ['square','direct','permute']:
        out['vs_'+k]=ci(d['cross'][:,0]-d[k][:,0],y)
    out['sha']=digest(f'ce_apcross{j}.npz')
    save('ce_cross',j,out)
init()
for j in '12':run(j)
print('DONE')
