"""Separate global semantics, patch-only final attention and gallery correspondence."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    ix=context(G)
    P=post(G,T)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    perm=t.randperm(len(G),device=G.device)
    rows={};mask=[]
    for group in ['none','shuffle','context']:
        if group=='none': M=P.square()
        else:
            M=(W if group=='context' else W[:,perm])@P
            M.square_()
        M.div_(M.sum(1,keepdim=True))
        for i in range(0,len(F),128):
            b=slice(i,i+128)
            if group=='none':
                seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
                mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
            for k,q in [('a',A),('q',Q)]:
                s=post(q[b],T)@M.T
                rows.setdefault(k+group,[]).append(metric(s,L,Y[b],j).cpu())
        del M
    d=evaluate(j,rows,'isolate')
    z=np.load(f'ce_apminimal{j}.npz')
    assert np.allclose(d['qcontext'],z['qg'],atol=1e-4)
    y=Y.cpu().numpy();out=results(d,t.cat(mask).numpy())
    for a,b in [('qnone','anone'),('qcontext','acontext'),('qcontext','qnone'),('acontext','anone')]:
        out[a+'_vs_'+b]=ci(d[a][:,0]-d[b][:,0],y)
    out['interaction']=ci((d['qcontext']-d['acontext']-d['qnone']+d['anone'])[:,0],y)
    out['sha']=digest(f'ce_apisolate{j}.npz')
    save('ce_isolate',j,out)
init()
for j in '12':run(j)
print('DONE')
