import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment

def counts(groups,labels,nclasses):
    out=np.zeros((int(groups.max())+1,nclasses),dtype=np.int64)
    np.add.at(out,(groups,labels),1)
    return out

def measure(q,g):
    m=q@g.T;size=q.sum(1)[:,None]*g.sum(1)[None,:]
    total=int(q.sum(0)@g.sum(0));assert total==int(m.sum())
    rr,cc=linear_sum_assignment(m,maximize=True)
    match=np.zeros(m.shape,dtype=bool);match[rr,cc]=True
    row=np.zeros_like(match);row[np.arange(len(m)),m.argmax(1)]=True
    biclique=q.argmax(1)[:,None]==g.argmax(1)[None,:]
    biclique&=(q.sum(1)>0)[:,None]&(g.sum(1)>0)[None,:]
    masks=dict(one_to_one=match,row_independent=row,dominant_class_biclique=biclique)
    if len(q)==len(g):masks['diagonal']=np.eye(len(q),dtype=bool)
    reports={}
    for name,mask in masks.items():
        tp=int(m[mask].sum());all_pairs=int(size[mask].sum())
        reports[name]=dict(positive_pairs=tp,selected_pairs=all_pairs,coverage=tp/total,precision=tp/max(all_pairs,1),group_edges=int(mask.sum()))
    assert reports['row_independent']['positive_pairs']>=reports['one_to_one']['positive_pairs']
    return dict(total_positive_pairs=total,query_groups=len(q),gallery_groups=len(g),reports=reports),dict(query_counts=q,gallery_counts=g,positive_pairs=m,pair_sizes=size,masks=masks)

def fixture():
    rng=np.random.default_rng(137);qg=rng.integers(0,3,17);gg=rng.integers(0,4,31)
    ql=rng.integers(0,5,17);gl=rng.integers(0,5,31)
    q=counts(qg,ql,5);g=counts(gg,gl,5);m=q@g.T
    explicit=np.array([[sum(ql[a]==gl[b] for a in range(17) for b in range(31) if qg[a]==i and gg[b]==j) for j in range(4)] for i in range(3)])
    assert np.array_equal(m,explicit)
    r,c=linear_sum_assignment(m,maximize=True)
    brute=max(sum(m[i,perm[i]] for i in range(3)) for perm in itertools.permutations(range(4),3))
    assert m[r,c].sum()==brute
    return dict(direct_count_error=0,hungarian_exhaustive_error=0,enumerated_assignments=24)
