"""Independent small-data checks for rank aggregation and post-hoc class counts."""
from itertools import combinations
from cr_minority import hyper,details
from cr_partition import by_mask
from collections import Counter
from cr_classes import decompose
from cr_grade import score_batch
from cr_ballot import lists,vote_order,project,panels,tie_order
from cr_qgrank import panels as baseline_panels
import numpy as np
import torch as t

def plurality(seq):
    c=Counter(seq).most_common()
    if len(c)<1 or (len(c)>1 and c[0][1]==c[1][1]):return -1
    return c[0][0]

def explicit_by_mask(ix,labels,blank):
    table=np.zeros((3,3),dtype=int)
    for i,j in combinations(range(len(ix)),2):
        part=2-int(blank[i])-int(blank[j])
        for a in ix[i]:
            for b in ix[j]:
                if a!=b and labels[a]==labels[b]:
                    table[labels[a],part]+=1
    return table

def reference(lists0,n,perm):
    mult=[];ranks=[]
    for member in lists0:
        u=Counter();v=Counter()
        for seq in member:
            for rank,idx in enumerate(seq):
                u[idx]+=1
                v[idx]+=len(seq)-rank
        mult.append(u);ranks.append(v)
    def score(i,h):
        return mult[h][i]*(mult[h][i]-1)//2
    def key(i,h,subtract):
        s=3*score(i,h)-sum(score(i,k) for k in range(4) if k!=h) if subtract else 0
        return -s,-mult[h][i],-ranks[h][i]
    return [sorted(perm,key=lambda item:key(item,h,flag)) for flag in [True,False] for h in range(4)]

def pair_counts(lists0,gl,y):
    same=Counter();other=Counter()
    for p,q in combinations(lists0,2):
        for i in p:
            for j in q:
                if gl[i]==gl[j]:
                    (same if i==j else other)[gl[i]]+=1
    denom=len(lists0)*(len(lists0)-1)//2*len(lists0[0])**2
    first=plurality([label for label,weight in other.items() for _ in range(weight)])
    hit=[plurality([gl[i] for i in patch]) for patch in lists0]
    good=hit.count(y)
    bad=Counter(h for h in hit if h not in (-1,y))
    counts=[sum(gl[i]==y for i in patch) for patch in lists0]
    return [same[y]*100/denom,(sum(same.values())-same[y])*100/denom,
            other[y]*100/denom,(sum(other.values())-other[y])*100/denom,first,
            100*(good>=2),good,max(bad.values(),default=0),100*(sum(counts)>0),100*(same[y]>0),
            100*sum(counts)/sum(map(len,lists0)),100*(good>0),sum(v>0 for v in counts),
            sum(gl[patch[0]]==y for patch in lists0)]

def check():
    t.set_num_threads(1)
    assert baseline_panels is panels
    rng=np.random.default_rng(42)
    nr=nc=ng=0
    for n in [12552,17100]:
        a,b=panels(n)['a'][0],panels(n)['b'][0]
        assert np.array_equal(np.sort(np.r_[a,b]),np.arange(n)) and len(a)==len(b)
    for k in [2,4,6]:
        n=4*k
        perm=t.tensor(tie_order(n))
        f=t.tensor(rng.integers(-2,3,size=(n,7)),dtype=t.float32)
        gl=t.tensor(rng.integers(0,3,size=n))
        y=t.tensor([0,1,2])
        indexed=[]
        for rep in range(4):
            x=t.tensor(rng.integers(-2,3,size=(3,49,7)),dtype=t.float32)
            x[0]=0
            x[1,:,0]=rep
            ix,_=lists(f[perm],x,k,perm)
            direct=x@f.T
            for h in range(3):
                for p in range(49):
                    assert ix[h,p].tolist()==sorted(perm.tolist(),key=lambda z:-float(direct[h,p,z]))[:k]
                    nr+=1
            indexed.append(ix)
        indices=t.stack(indexed,1)
        order,v=vote_order(indices,n,perm)
        parts=decompose(indices,gl,y,3).numpy()
        empty=t.tensor(rng.integers(0,2,size=(len(y),49)),dtype=t.bool)
        empty[0]=True
        empty[1]=False
        tables=by_mask(indices,gl,empty,3).numpy()
        extra=t.tensor(np.stack([rng.permutation(n) for _ in range(9)]).reshape(3,3,n))
        ranked=t.cat([order,extra],1)
        for h in range(3):
            aslist=indices[h].tolist()
            assert order[h].tolist()==reference(aslist,n,perm.tolist())
            for r in range(4):
                want=pair_counts(aslist[r],gl.tolist(),int(y[h]))
                assert np.allclose(want,parts[h,r],atol=2e-5)
                wanted=explicit_by_mask(aslist[r],gl.tolist(),empty[h].tolist())
                assert np.array_equal(wanted,tables[h,r])
                nc+=1
        for j in '12':
            stats=score_batch(ranked,gl,y,j,k,3).numpy()
            for h in range(3):
                correct=lambda a:int(gl[a]==y[h])
                base={i for i in ranked[h,-2,:k].tolist() if correct(i)}
                for r,arr in enumerate(ranked[h].tolist()):
                    cut=len(arr) if j=='1' else k
                    hit=[i+1 for i,a in enumerate(arr[:cut]) if correct(a)]
                    curr={i for i in arr[:k] if correct(i)}
                    ap=sum((i+1)/p for i,p in enumerate(hit))*100/max(1,len(hit))
                    pk=k//2 if j=='1' else k
                    want=[ap,100*sum(correct(a) for a in arr[:pk])/pk,100*len(curr)/k,
                          100*len(curr-base)/k,100*len(base-curr)/k,
                          plurality([int(gl[i]) for i in arr[:k]]),int(bool(curr))]
                    assert np.allclose(stats[h,r],want,atol=2e-5)
                    ng+=1
        # Compare vectorized transfer with a source-only mean computed in NumPy.
        s=t.tensor(rng.normal(size=(n,12)),dtype=t.float64)
        d=t.tensor(rng.normal(size=(n,12)),dtype=t.float64)
        mu=s.numpy().mean(0)
        norm=lambda mat:mat/np.linalg.norm(mat,axis=-1,keepdims=True)
        center=norm(s.numpy()-mu)[order[:,:,:k].numpy()].mean(2)
        sim=center@norm(d.numpy()-mu).T
        assert np.array_equal(project(order,s,d,k).numpy(),np.argsort(-sim,axis=2,kind='stable'))
    print('Independent checks passed',nr,'patch lists,',nc,'pair decompositions,',ng,'retrieval metrics')

def check_overlap():
    tests=0
    for n in range(2,8):
        lut=hyper(n)
        for a in range(n+1):
            for b in range(n+1):
                vals=np.array([sum(i<a for i in s) for s in combinations(range(n),b)])
                assert np.allclose(lut[a,b],[(vals>=1).mean(),(vals>=2).mean()])
                tests+=1
    # Three repeated positives, two repeated rivals, a tie and a switched patch.
    a=np.array([[[0,0,0,1,1,-1,0]]])
    b=np.array([[[0,0,0,1,1,-1,1]]])
    z=details(a,b,np.array([0]),2)[0,0]
    assert z[4]==3 and z[5]==2 and z[6]==1 and z[9]==2 and z[11]==100
    assert z[7]==0 and z[8]==0
    print('Overlap expectations checked',tests)
if __name__=='__main__':
    check()
    check_overlap()
