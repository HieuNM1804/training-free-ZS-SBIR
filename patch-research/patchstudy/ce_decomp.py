"""At fixed vocabulary and graph, separate concentration from normalization."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    idx=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,idx,1./idx.shape[1])
    M=W@post(B,T)
    del W
    M2=M.square()
    c=M2.sum(1)
    rows={}
    mask=[]
    for i in range(0,len(F),128):
        b=slice(i,i+128)
        seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
        mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
        q=post(Q[b],T)
        a=q@M.T
        h=q@M2.T
        for name,s in [('mean',a),('sharp',h),('sharp_norm',h/c),('norm',a/c),('cosine',a/c.sqrt())]:
            rows.setdefault(name,[]).append(metric(s,L,Y[b],j).cpu())
    d=evaluate(j,rows,'decomp')
    z=np.load(f'ce_apagreement{j}.npz')
    for k,r in [('mean','mean'),('sharp_norm','power')]:
        assert np.max(np.abs(z[r]-d[k]))<1.0
    out=results(d,t.cat(mask).numpy())
    out['vs_power']={k:ci(v[:,0]-d['sharp_norm'][:,0],z['y']) for k,v in d.items()}
    out['sha']=digest(f'ce_apdecomp{j}.npz')
    save('ce_decomp',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
