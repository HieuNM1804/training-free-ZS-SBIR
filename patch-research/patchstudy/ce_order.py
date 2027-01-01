"""Hold 200 photo IDs fixed. Interchange vocabulary projection and local averaging."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    mean=W@G
    L,Y=target(j)
    rows={}; mask=[]
    for k in ['arithmetic','geometric','unit']:
        if k=='arithmetic': R=W@post(G,T)
        elif k=='geometric': R=post(mean,T)
        else: R=post(normalize(mean,dim=1),T)
        R.square_();R.div_(R.sum(1,keepdim=True))
        for i in range(0,len(Q),128):
            b=slice(i,i+128)
            if k=='arithmetic':
                seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
                mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
            s=post(Q[b],T)@R.T
            rows.setdefault(k,[]).append(metric(s,L,Y[b],j).cpu())
        del R
    d=evaluate(j,rows,'order'); z=np.load(f'ce_apminimal{j}.npz')
    assert np.allclose(d['arithmetic'],z['qg'],atol=1e-4)
    assert np.array_equal(z['y'],Y.cpu().numpy())
    out=results(d,t.cat(mask).numpy())
    for k in ['geometric','unit']:
        out[k+'_minus_arithmetic']=ci(d[k][:,0]-d['arithmetic'][:,0],z['y'])
    out['norm']=np.percentile(mean.norm(dim=1).cpu().numpy(),[10,50,90]).tolist()
    out['sha']=digest(f'ce_aporder{j}.npz');save('ce_order',j,out)
init()
for j in '12':run(j)
print('DONE')
