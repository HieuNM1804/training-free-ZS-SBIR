"""Moment bounds for the overlap of two improvements. Only reads offline evaluator counts."""
from itertools import permutations,product,combinations
from pathlib import Path
import numpy as np,json,hashlib
P=Path(__file__).resolve().parent
edges=list(permutations(range(4),2))
cells=np.array(list(product((0,1),repeat=4))[1:-1],dtype=np.int64)
A=np.array([cells[:,i]*(1-cells[:,j]) for i,j in edges])
r=[]
for j in range(len(edges)):
    if np.linalg.matrix_rank(A[r+[j]])>len(r):r.append(j)
assert len(r)==9
M=A[r]
target=np.all(cells==[1,0,1,0],axis=1).astype(int)

def vertices(sign):
    found=set()
    for I in combinations(range(len(cells)),len(r)):
        a=M[:,I].T
        if abs(np.linalg.det(a))<0.5:continue
        y=np.linalg.solve(a,target[list(I)])
        if np.max(sign*(y@M-target))>1.e-6:continue
        for den in range(1,65):
            u=np.rint(den*y).astype(int)
            if np.max(np.abs(den*y-u))<1.e-6:break
        else:raise AssertionError('non-rational vertex')
        assert np.all(sign*(u@M-den*target)<=0)
        found.add((den,tuple(u)))
    return sorted(found)
low,high=vertices(1),vertices(-1)

def limit(counts):
    # Every dual witness is checked as an integer inequality on all binary cells.
    def side(vs,lo):
        values=[]
        for den,y in vs:
            n=counts[...,r]@np.array(y)
            values.append(-((-n)//den) if lo else n//den)
        return (np.max if lo else np.min)(values,axis=0)
    lo,hi=side(low,True),side(high,False)
    assert np.all((0<=lo)&(lo<=hi)&(hi<=np.minimum(counts[...,0],counts[...,8])))
    return lo,hi

def load(study):
    files=sorted((P.parent/study/'segments').glob('*/*.npz'));assert len(files)==142
    ids=[];labels=[];data=[]
    for f in files:
        m=json.loads(f.with_suffix('.json').read_bytes());assert hashlib.sha256(f.read_bytes()).hexdigest()==m['sha']
        with np.load(f) as z:
            ids.extend(z['sketches']);labels.extend(z['class_ids']);data.append(z['pair_changes'][:,:,[0,1,4,5]])
    assert len(set(ids))==len(ids)==14179 and len(set(labels))==25
    return np.concatenate(data).astype(np.int64),m,np.array(labels)

def assess(data,m,y,names):
    def count(i,j):
        a,b=[m['modes'].index(names[k]) for k in (i,j)]
        if [a,b] in m['pairs']:return data[:,m['pairs'].index([a,b]),::2]
        return data[:,m['pairs'].index([b,a]),1::2]
    c=np.stack([count(i,j)for i,j in edges],-1)
    draws=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
    out={}
    for typ,v in [('triples',c[:,0]),('top',c[:,1])]:
        l,h=limit(v);z=np.stack((v[:,0],v[:,8],l,h),1);s=np.array([z[y==i].sum(0)for i in range(25)])
        def stats(a,b,x,y):return np.array([x/a,y/a,x/b,y/b])
        u=stats(*s.sum(0));ci=np.percentile(stats(*(draws@s).T),[2.5,97.5],axis=1).T
        out[typ]=dict(counts=s.sum(0).tolist(),bounds=u.tolist(),ci95=ci.tolist(),classes=s.tolist())
        print(names,typ,s.sum(0),np.round(u,4),np.round(ci.T,3))
    return out
if __name__=='__main__':
    cases=np.r_[np.eye(14,dtype=np.int64),np.random.default_rng(42).integers(0,100,size=(20000,14))];l,h=limit(cases@A.T);assert np.all((l<=cases@target)&(cases@target<=h))
    out={}
    for k,groups in [('P205',['RFP RL PL BothL','RFP RSpace RScale RShape','RFP RScale RSpace RShape']),('P207',['NativeOff NativePOff NativeQOff CLIP'])]:
        data,m,y=load(k)
        for g in groups:out[g]=assess(data,m,y,g.split())
    (P/'overlap.json').write_text(json.dumps(out,indent=2))
