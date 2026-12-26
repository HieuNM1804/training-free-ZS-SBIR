"""Only post-hoc analysis. A sign certificate is never used for ranking."""
import itertools
import numpy as np

def ceiling(d):
    # d_i counts distinct negatives certified above each positive i.
    j=np.arange(1,len(d)+1)
    return np.mean(j/(j+np.sort(d)))

def check():
    checked=0
    for R in range(1,7):
        j=np.arange(1,R+1)
        for d in itertools.product(range(5),repeat=R):
            # Any feasible ordering has at least this running maximum ahead.
            m=np.maximum.accumulate(d)
            opt=ceiling(d);ap=np.mean(j/(j+m))
            assert ap<=opt+1e-12
            assert opt<=1-np.mean(np.asarray(d)/(R+m))+1e-12
            checked+=1
    return checked
if __name__=='__main__': print('small arrangements',check())
