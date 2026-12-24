"""Check source and category accounting, including exact ties, without any benchmark data."""
import numpy as np
from source_eval import source_scores,SOURCE_FIELDS
rng=np.random.default_rng(42)
for n in (4,17,103):
 for i in range(25):
    rel=rng.random(n)>.5;rel[:3]=True,True,False
    s=rng.uniform(-1,1,(6,n)).astype('f')
    if i%2:s=s.round(1)
    if i==0:s[:]=1
    pred=(s+1)*.5
    order=np.argsort(-pred,axis=1,kind='stable')
    idx=int(rng.choice(np.flatnonzero(rel)))
    out=source_scores(s,pred,order,rel,idx)
    for row,(raw,kd,r) in enumerate(zip(s,pred,order)):
        a=list(r);b=[j for j in a if rel[j]]
        neg=[j for j in a if not rel[j]];pos=[j for j in b if j!=idx]
        contribution=sum((k+1)/(a.index(j)+1) for k,j in enumerate(b) if j!=idx)/len(b)
        cmp=kd[idx]-kd[pos]; other=raw[pos].astype(float).mean(); wrong=raw[neg].astype(float).mean()
        expected=[a.index(idx)+1,b.index(idx)+1,((cmp>0).sum()+.5*(cmp==0).sum())/len(pos),raw[idx]-other,other-wrong,raw[idx],other,wrong,contribution,idx in a[:10],idx in b[:10],(cmp==0).sum(),len(b)]
        np.testing.assert_allclose(out[row],expected,atol=1e-12,rtol=0)
print('source ledger passed',len(SOURCE_FIELDS),'fields, 450 rankings')
