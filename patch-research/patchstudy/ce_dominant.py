"""How much of a wrong first page is explained by one lexical coordinate?"""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    M=W@post(G,T)
    del W
    M.square_();M.div_(M.sum(1,keepdim=True))
    L,Y=target(j);rows={};stats=[]
    for i in range(0,len(Q),128):
        b=slice(i,i+128);q=post(Q[b],T)
        s=q@M.T
        top=s.topk(200,1).indices
        u=t.zeros_like(s).scatter_(1,top,1/200)
        contrib=q*(u@M)
        best,word=contrib.max(1)
        frac=best/contrib.sum(1)
        only=q.gather(1,word[:,None])*M.T[word]
        left=s-only
        for name,r in [('all',s),('only',only),('rest',left)]:
            rows.setdefault(name,[]).append(metric(r,L,Y[b],j).cpu())
        stats.append(t.stack([frac,word.float(),(1+(q>q.gather(1,word[:,None])).sum(1)).float()],1).cpu())
    d=evaluate(j,rows,'dominant');z=np.load(f'ce_apminimal{j}.npz'); assert np.allclose(d['all'],z['qg'],atol=1e-4)
    f,w,r=t.cat(stats).numpy().T
    out={};x=d['all'][:,2]
    for key,h in [('all',x>=0),('miss',x<10),('mixed',(x>=10)&(x<90)),('hit',x>=90)]:
        out[key]=[int(h.sum()),*np.quantile(f[h],[.25,.5,.75]).tolist(),float((r[h]==1).mean()),float(np.median(r[h])),*[float(d[n][h,0].mean()) for n in ('all','only','rest')]]
    delta=d['rest'][:,0]-d['all'][:,0]
    out['ideal_recovery']=float(np.maximum(delta,0).mean());out['damage']=float(np.maximum(-delta,0).mean())
    out['sha']=digest(f'ce_apdominant{j}.npz');save('ce_dominant',j,out)
init()
for j in '12':run(j)
print('DONE')
