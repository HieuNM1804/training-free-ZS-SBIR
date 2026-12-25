"""Bound AP gain for promotion of the source, holding all other relative orders fixed."""
import numpy as np
import bound
from itertools import combinations

def one(R,j,s,f):
    i=np.arange(1,j,dtype=float)
    lo=f+i-1;hi=s-j+i
    assert np.all(lo<=hi)
    r=np.clip(2*i,lo,hi);r[:1]=f
    gain=lambda t:(t-i)/(t*(t+1))
    a=gain(r);b=np.minimum(gain(lo),gain(hi));b[:1]=a[:1]
    return (1.-j/s+np.array([b.sum(),a.sum()]))*100./R

def test():
    n=0
    for R in range(1,10):
        for rr in combinations(range(1,11),R):
            for j,s in enumerate(rr,1):
                lo,hi=one(R,j,s,rr[0]);ap=lambda v:100*np.mean(np.arange(1,R+1)/v)
                after=[1]+[i+1 for i in rr[:j-1]]+list(rr[j:]);g=ap(after)-ap(rr)
                assert lo-1.e-9<=g<=hi+1.e-9 and hi<=100*bound.bound(R,1)+1.e-9;n+=1
    return n

def audit(z):
    n=z['joint'].sum((1,2,3));R=np.rint((17100-np.sqrt(17100**2-4*n))/2).astype(int)
    assert np.all(R*(17100-R)==n) and len(R)==14179
    result={'tests':test()}
    for ix,key in [(0,'CLIP'),(1,'FP'),(4,'Psham')]:
        s,j=z['path_data'][:,7,ix,:2].astype(int).T;f=z['tail'][:,ix,6].astype(int)
        assert np.all((f<=s)&(s>=j)&(j<=R)&((j==1)==(f==s)))
        result[key]=np.mean([one(*v)for v in zip(R,j,s,f)],axis=0).tolist()
    return result
if __name__=='__main__':
    import report
    _,z=report.load();v=audit(z);print(v);report.write('gauge.json',v)
