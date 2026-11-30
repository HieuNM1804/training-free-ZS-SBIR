import numpy as np
from scipy.special import gammaln

def evidence(v):
    a=1./len(v)
    assert np.isfinite(v).all() and (v>=0).all()
    return float(gammaln(1.)-gammaln(1.+v.sum())+(gammaln(v+a)-gammaln(a)).sum())

def agglomerate(vectors):
    vectors=np.asarray(vectors,dtype=np.float64);n,k=vectors.shape
    values=[v.copy() for v in vectors];scores=[evidence(v) for v in values]
    members=[[i] for i in range(n)];active=list(range(n));trace=[]
    gains=np.full((2*n,2*n),-np.inf)
    for i in range(n):
        for j in range(i):gains[i,j]=gains[j,i]=evidence(values[i]+values[j])-scores[i]-scores[j]
    initial=sum(scores)
    while len(active)>1:
        matrix=gains[np.ix_(active,active)];ii,jj=np.unravel_index(np.argmax(matrix),matrix.shape)
        best=float(matrix[ii,jj])
        if best<=1e-8:break
        i,j=active[ii],active[jj];new=len(values)
        values.append(values[i]+values[j]);scores.append(evidence(values[-1]))
        members.append(sorted(members[i]+members[j]));active=[a for a in active if a not in (i,j)]
        for a in active:gains[new,a]=gains[a,new]=evidence(values[new]+values[a])-scores[new]-scores[a]
        active.append(new);trace.append(dict(left=i,right=j,new=new,gain=best))
    active.sort(key=lambda a:min(members[a]));labels=np.empty(n,dtype=np.int64)
    for group,node in enumerate(active):labels[members[node]]=group
    direct=sum(evidence(vectors[labels==group].sum(0)) for group in range(len(active)))
    error=abs(direct-initial-sum(t['gain'] for t in trace))
    largest=max((evidence(values[i]+values[j])-scores[i]-scores[j] for ii,i in enumerate(active) for j in active[:ii]),default=-np.inf)
    assert error<1e-6 and largest<=1e-8,(error,largest)
    return labels,dict(trace=trace,groups=len(active),objective_initial=initial,objective_final=direct,telescoping_error=error,largest_remaining_gain=float(largest) if np.isfinite(largest) else None)

def fixture():
    votes=[0,1,0,2,0,1];counts=np.zeros(3);predictive=0.
    for word in votes:
        predictive+=np.log((counts[word]+1/3)/(counts.sum()+1));counts[word]+=1
    error=abs(predictive-evidence(counts));assert error<1e-12
    a=np.array([20.,0.,0.]);b=np.array([0.,20.,0.])
    positive=evidence(a+a)-2*evidence(a);negative=evidence(a+b)-evidence(a)-evidence(b)
    assert positive>0 and negative<0
    labels,info=agglomerate(np.stack([a,a,b,b]));assert np.array_equal(labels,[0,0,1,1])
    assert abs(evidence(np.zeros(3)))<1e-12
    return dict(predictive_error=error,same_word_gain=positive,different_word_gain=negative,trace_check=info)
