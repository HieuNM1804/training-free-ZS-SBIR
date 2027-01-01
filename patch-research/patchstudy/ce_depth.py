"""Locate the projection loss by directly measuring relevant ranks at shared cutoffs."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    P=post(G,T)
    X=t.cat([t.ones_like(G[:,:1]),G],1)
    U=t.linalg.qr(X.double(),mode='reduced').Q.float()
    h=U.square().sum(1,keepdim=True)
    R=U@(U.T@P)
    R.addcmul_(P,h,value=-1).clamp_min_(0).square_()
    R.div_(R.sum(1,keepdim=True))
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    M=W@P
    del W,P
    M.square_();M.div_(M.sum(1,keepdim=True))
    L,Y=target(j)
    classes=t.bincount(L)
    ranks=t.arange(1,len(G)+1,device=G.device)
    out={}
    for name,bank in [('fixed',M),('projection',R)]:
        rows=[]
        for i in range(0,len(Q),128):
            s=post(Q[i:i+128],T)@bank.T
            ids=s.argsort(dim=1,descending=True,stable=True)
            y=Y[i:i+128]
            hit=(L[ids]==y[:,None]).float()
            cnt=hit.cumsum(1)
            ap=(hit*cnt/ranks).cumsum(1)
            count=classes[y]
            rows.append(t.stack([ap[:,-1]/count,ap[:,199]/cnt[:,199].clamp_min(1),cnt[:,199]/200,*[cnt[:,k-1]/count for k in [200,500,1000,2000]],(hit*ranks).sum(1)/count/100],1).cpu())
        out[name]=t.cat(rows).numpy().astype(float)*100
    y=Y.cpu().numpy()
    answer={k:v.mean(0).tolist() for k,v in out.items()}
    answer['columns']=['full_ap','ap_at_200','p200','r200','r500','r1000','r2000','mean_relevant_rank']
    answer['diff']=[ci(c,y) for c in (out['projection']-out['fixed']).T]
    save('ce_depth',j,answer)
init()
for j in '12':run(j)
print('DONE')
