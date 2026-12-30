from math import comb,exp,log
from itertools import combinations
import numpy as np
from pathlib import Path
from textwrap import dedent
w=(Path(__file__).parent/'image/experiments/one_sketch/worker.py').read_text()
code=dedent(w[w.index('        r=np.arange(V+2)'):w.index('        self.alpha=')])
for V,m in ((7,3),(10,5),(12,7)):
    exec(code)
    mean=[];diff=[]
    for ranks in combinations(range(1,V+1),m):
        lookup=np.exp(A[list(ranks)]+h).sum(0)
        direct=[]
        for s in range(1,m+1):
            total=0.;Z=0.
            for R in range(s,V+1):
                weight=1./(R+1);Z+=weight
                n=sum(i<=R for i in ranks)
                total+=weight*comb(n,s)*comb(V,s)/(comb(m,s)*comb(R,s))
            direct.append(total/Z)
        diff.append(abs(lookup-direct).max());mean.append(lookup)
    print(V,m,len(mean),max(diff),abs(np.mean(mean,axis=0)-1).max())
    assert max(diff)<1e-9 and abs(np.mean(mean,axis=0)-1).max()<1e-10
