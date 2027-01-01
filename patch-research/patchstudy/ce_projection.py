"""Predict the part of a photo lexicon shared across visual directions.
No neighbor selection. Compare the diagonal-free operator to its self-inclusive control.
"""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    P=post(G,T)
    X=t.cat([t.ones_like(G[:,:1]),G],1)
    U=t.linalg.qr(X.double(),mode='reduced').Q.float()
    # Streaming orthogonal projection, with and without a self vote.
    h=U.square().sum(1,keepdim=True)
    R=U@(U.T@P)
    assert h.max()<1
    L,Y=target(j)
    rows={};mask=[]
    for k in ['inclusive','loo']:
        if k=='loo':
            for b in range(0,len(R),256):
                ids=slice(b,b+256)
                R[ids].addcmul_(P[ids],h[ids],value=-1).div_(1-h[ids])
        M=R.clamp_min(0).square_()
        M.div_(M.sum(1,keepdim=True))
        for i in range(0,len(Q),128):
            b=slice(i,i+128)
            if k=='inclusive':
                seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
                mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
            s=post(Q[b],T)@M.T
            rows.setdefault(k,[]).append(metric(s,L,Y[b],j).cpu())
        del M
    d=evaluate(j,rows,'projection'); z=np.load(f'ce_apminimal{j}.npz')
    assert np.array_equal(z['y'],Y.cpu().numpy())
    d['fixed']=z['qg']
    out=results(d,t.cat(mask).numpy())
    for k in ['inclusive','fixed']:
        out['loo_minus_'+k]=ci(d['loo'][:,0]-d[k][:,0],z['y'])
    out['leverage']=np.percentile(h.cpu().numpy(),[0,50,100]).tolist()
    out['sha']=digest(f'ce_approjection{j}.npz');save('ce_projection',j,out)
init()
for j in '12':run(j)
print('DONE')
