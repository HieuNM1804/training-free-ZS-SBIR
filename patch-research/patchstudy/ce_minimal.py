"""At fixed gallery context, replace the readout on each side separately."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    rows={};mask=[]
    for name,X in [('g',G),('b',B)]:
        M=W@post(X,T)
        M.square_().div_(M.sum(1,keepdim=True))
        for i in range(0,len(F),128):
            b=slice(i,i+128)
            if name=='g':
                seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
                mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
            for k,q in [('a',A),('q',Q)]:
                s=post(q[b],T)@M.T
                rows.setdefault(k+name,[]).append(metric(s,L,Y[b],j).cpu())
        del M
    d=evaluate(j,rows,'minimal')
    z=np.load(f'ce_apagreement{j}.npz')
    assert np.allclose(d['qb'],z['power'],atol=1e-4)
    out=results(d,t.cat(mask).numpy())
    for a,b in [('qb','qg'),('qg','ag'),('qb','ag'),('ab','ag')]:
        out[a+'_vs_'+b]=ci(d[a][:,0]-d[b][:,0],z['y'])
    out['sha']=digest(f'ce_apminimal{j}.npz')
    save('ce_minimal',j,out)
init()
for j in '12':run(j)
print('DONE')
