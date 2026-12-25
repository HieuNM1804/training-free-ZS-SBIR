"""Worst-case AP boost with at most k correct photos receiving new scores."""
import numpy as np
from itertools import combinations

def bound(R,k):
    k=min(R,k);i=np.arange(1,R-k+1,dtype=np.float64)
    r=np.ceil(((2*i-1)+np.sqrt((2*i-1)**2+4*i*(1+k)))/2)
    return (k+np.sum(k*(r-i)/(r*(r+k))))/R

def test():
    count=0
    for R in range(1,9):
        assert abs(R*bound(R,1)-(1+sum(1/(4*i+2) for i in range(1,R))))<1e-12
        ap=lambda rr:np.mean(np.arange(1,R+1)/np.array(rr))
        for ranks in combinations(range(1,10),R):
            for k in range(1,min(4,R)+1):
                gain=-1
                for sel in combinations(range(R),k):
                    new=list(range(1,k+1))+[r+k-sum(j<i for j in sel)for i,r in enumerate(ranks)if i not in sel]
                    gain=max(gain,ap(new)-ap(ranks));count+=1
                assert gain<=bound(R,k)+1.e-12
                assert np.isclose(ap(list(range(1,k+1))+[r+k for r in ranks[:R-k]])-ap(ranks),gain)
    return count

def compute(z):
    n=z['joint'].sum((1,2,3));R=np.rint((17100-np.sqrt(17100**2-4*n))/2).astype(int)
    assert np.all(R*(17100-R)==n) and len(R)==14179 and R.max()<8550
    cls=z['class_ids'];rc=[]
    for c in range(25):
        v,=np.unique(R[cls==c]);rc.append(v)
    assert sum(rc)==17100
    def cap(k):return np.array([bound(r,k)for r in rc])[cls]*100
    data={k:float(cap(k).mean())for k in range(1,16)}
    return dict(test=test(),R=rc,queries=np.bincount(cls).tolist(),worst_class_one=float(cap(1).max()),means=data)
if __name__=='__main__':
    import report
    _,z=report.load();v=compute(z);print(v);report.write('effects.json',v)
