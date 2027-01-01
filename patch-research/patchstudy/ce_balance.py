"""Control the per-word mass shift from concentration by fixing both marginals."""
from ce_read import *

def balance(M,steps=128):
    target=M.sum(0)
    K=M.square()
    c=t.ones_like(target)
    for _ in range(steps):
        r=1/(K@c).clamp_min(1e-32)
        c=target/(r@K).clamp_min(1e-32)
    K.mul_(c)
    K.div_(K.sum(1,keepdim=True))
    return K,float((K.sum(0)-target).abs().sum()/len(M))

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    M=W@post(B,T)
    del W
    R,delta=balance(M)
    assert delta<.001,delta
    M2=M.square()
    M2.div_(M2.sum(1,keepdim=True))
    old=float((M2.sum(0)-M.sum(0)).abs().sum()/len(M))
    rows={};mask=[]
    for i in range(0,len(Q),128):
        b=slice(i,i+128)
        q=post(Q[b],T)
        for key,H in [('plain',M),('power',M2),('balanced',R)]:
            rows.setdefault(key,[]).append(metric(q@H.T,L,Y[b],j).cpu())
        seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
        mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
    d=evaluate(j,rows,'balance')
    y=Y.cpu().numpy()
    out=results(d,t.cat(mask).numpy())
    out['error_l1']=[old,delta]
    for k in ['power','plain']:
        out['vs_'+k]=ci(d['balanced'][:,0]-d[k][:,0],y)
    out['class_delta_vs_power']=[round(float((d['balanced'][y==k,0]-d['power'][y==k,0]).mean()),5) for k in np.unique(y)]
    out['sha']=digest(f'ce_apbalance{j}.npz')
    save('ce_balance',j,out)
init()
for j in '12':run(j)
print('DONE')
