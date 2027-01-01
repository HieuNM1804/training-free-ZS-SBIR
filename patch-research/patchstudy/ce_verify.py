"""Verify the ranking intervention by zeroing q before multiplication.
Independently compute slopes by unweighted sketch pairs within each stratum,
corrected by stratum size to recover the fixed effects estimand.
"""
from ce_matched import *

def audit(a,y):
    w,r,p,b,d=a.T
    x=np.log2(r)
    terms=np.zeros((int(y.max()+1),5))
    _,g=np.unique(np.stack((y,w),1),axis=0,return_inverse=True)
    for i in range(int(g.max())+1):
        ix=np.flatnonzero(g==i)
        h,k=np.triu_indices(len(ix),1)
        diff=np.stack([v[ix[h]]-v[ix[k]] for v in [x,p,b,d,d-b]],1)
        terms[int(y[ix[0]])]+=diff[:,0]@diff/len(ix)
    total=terms.sum(0)
    v=total[1:]/total[0]
    assert abs(v[2]-v[1]-v[3])<1e-8
    loo=total-terms
    coef=loo[:,1:]/loo[:,:1]
    return {'pooled':v.tolist(),'min':coef.min(0).tolist(),'max':coef.max(0).tolist()}

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    M=index(G,T,200)
    data=np.load('ce_matched_local'+j+'.npz')
    L,Y=target(j);y=data['y'];assert np.array_equal(y,Y.cpu().numpy())
    full=data['full'];aps=[]
    for i in range(0,len(Q),128):
        b=slice(i,i+128);q=post(Q[b],T)
        word=t.tensor(full[b,0],device=q.device,dtype=t.long)
        q.scatter_(1,word[:,None],0.)
        aps.append(metric(q@M.T,L,Y[b],j)[:,0].cpu())
    alt=full.copy();alt[:,4]=t.cat(aps).numpy()
    err=np.abs(alt[:,4]-full[:,4]);out={k:audit(data[k],y) for k in ['full','ab','ba']}
    out['zeroed']=audit(alt,y)
    out['abs_AP_error']=[float(err.mean()),float(err.max()),int((err>0.01).sum())]
    save('ce_verify',j,out)
init()
for j in '12':run(j)
print('DONE')
