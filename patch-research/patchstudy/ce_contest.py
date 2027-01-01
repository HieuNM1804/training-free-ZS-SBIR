"""Can the sketch veto a gallery word? Test against equally sharp query evidence."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    M=W@post(G,T)
    del W
    M.square_();M.div_(M.sum(1,keepdim=True))
    L,Y=target(j);rows={}
    for i in range(0,len(Q),128):
        b=slice(i,i+128);q=post(Q[b],T)
        # Probability that a competing word drawn from q has no higher support.
        v,ids=q.sort(dim=1)
        frac=t.zeros_like(q).scatter_(1,ids,v.cumsum(1))
        # Attribute changes to the sketch rather than to discarding random words.
        for name,r in [('base',q),('contest',q*frac),('sharp',q.square()),('perm',q*frac[:,t.randperm(len(T),device=T.device)])]:
            s=r@M.T
            rows.setdefault(name,[]).append(metric(s,L,Y[b],j).cpu())
    d=evaluate(j,rows,'contest');z=np.load(f'ce_apminimal{j}.npz'); assert np.allclose(d['base'],z['qg'],atol=1e-4)
    out={}; y=z['y'];miss=d['base'][:,2]<10; hit=d['base'][:,2]>=90
    for k,v in d.items():
        g=v[:,0]-d['base'][:,0]
        out[k]=[float(v[:,0].mean()),float(v[:,1].mean()),float(g[miss].mean()),float(g[hit].mean()),float(g.clip(min=0).mean()),float((-g).clip(min=0).mean())]
        out[k+'_ci']=ci(g,y)
    out['vs_sharp']=ci(d['contest'][:,0]-d['sharp'][:,0],y)
    out['sha']=digest(f'ce_apcontest{j}.npz');save('ce_contest',j,out)
init()
for j in '12':run(j)
print('DONE')
