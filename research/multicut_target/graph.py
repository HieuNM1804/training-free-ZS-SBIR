import math
import numpy as np

def costs(features):
    f=features/np.linalg.norm(features,axis=1,keepdims=True)
    similarity=f@f.T;ix=np.triu_indices(len(f),1);v=similarity[ix]
    assert v.max()>v.min()
    probabilities=(v-v.min())/(v.max()-v.min())
    p=np.array([float(format(x,'.6f')) for x in probabilities],dtype=np.float32)
    numerator=np.maximum(np.float32(.001),p)
    denominator=np.maximum(np.float32(.001),np.float32(1)-p)
    edge=np.log((numerator/denominator).astype(np.float64)).astype(np.float32).astype(np.float64)
    independent=np.array([np.float32(math.log(float(np.float32(max(np.float32(.001),x)/max(np.float32(.001),np.float32(1)-x))))) for x in p],dtype=np.float64)
    assert np.array_equal(edge,independent)
    matrix=np.zeros(similarity.shape);matrix[ix]=edge;matrix[(ix[1],ix[0])]=edge
    return matrix,dict(cosine_min=float(v.min()),cosine_max=float(v.max()),scalar_cost_error=0.)

def contract(matrix):
    n=len(matrix);weights=matrix.copy();np.fill_diagonal(weights,-np.inf)
    groups={i:[i] for i in range(n)};trace=[]
    while len(groups)>1:
        i,j=np.unravel_index(np.argmax(weights),weights.shape);gain=float(weights[i,j])
        if gain<=0:break
        if i>j:i,j=j,i
        assert i in groups and j in groups
        for k in groups:
            if k not in [i,j]:weights[i,k]=weights[k,i]=weights[i,k]+weights[j,k]
        groups[i]+=groups.pop(j);weights[j,:]=-np.inf;weights[:,j]=-np.inf
        trace.append(dict(left=int(i),right=int(j),gain=gain))
    labels=np.empty(n,dtype=np.int64)
    for label,key in enumerate(sorted(groups)):labels[groups[key]]=label
    initial=float(np.triu(matrix,1).sum());cut=float(np.triu(matrix*(labels[:,None]!=labels[None,:]),1).sum())
    error=abs(initial-cut-sum(t['gain'] for t in trace));assert error<1e-7
    pair_gains=[float(matrix[np.ix_(a,b)].sum()) for i,a in enumerate(groups.values()) for b in list(groups.values())[:i]]
    largest=max(pair_gains,default=0.);assert largest<=1e-7
    return labels,dict(groups=len(groups),initial_energy=initial,cut_energy=cut,telescoping_error=error,largest_remaining_gain=largest,trace=trace)

def fixture():
    expected=np.array([0,0,0,1,1]);w=np.where(expected[:,None]==expected[None,:],2.,-3.);np.fill_diagonal(w,0)
    labels,report=contract(w);assert np.array_equal(labels,expected)
    return report
