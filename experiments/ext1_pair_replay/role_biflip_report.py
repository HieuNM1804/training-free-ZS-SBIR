"""Check strict crossings and rank loss on toy orders before interpreting the T4 report."""
from itertools import permutations
from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_biflip-plan.md')=='55ca09a8af4a70882e8e201d575498dadd68a7ca99b94f97ad56bf89b1fb706e'
f=np.load(d/'role_biflip.npz')
for k,n in [('code','role_biflip'),('rp','role_preference'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[k]==sha(p.with_name(n+'.py'))
print(f['gpu'],f['code'],sha(d/'role_biflip.npz'))
trials=0
for n in range(2,7):
    o=np.array(list(permutations(range(n))));r=np.argsort(o)+1
    for m in range(1,n):
        j=np.arange(1,m+1);pos=r[:,:m];neg=r[:,m:];rank=np.sort(pos,axis=1)
        ap=np.mean(j/rank,axis=1);loss=pos[:,:,None]>neg[:,None,:];k=loss.sum(2);count=m-loss.sum(1)
        for a,inv in enumerate(loss):
            left=(inv&loss).sum(2)
            assert (np.mean(left/(m+k[a]),axis=1)<=1-ap+1e-12).all()
            F=np.pad(np.cumsum(j/(m*rank[a]*rank),axis=1),((0,0),(1,0)))
            mov=count-count[a];D=np.take_along_axis(F,count,axis=1)-F[:,count[a]]
            slope=D/np.where(mov==0,1,mov)
            gains=(inv&~loss).sum(1);cost=(~inv&loss).sum(1)
            assert np.max(np.abs((slope*(gains-cost)).sum(1)-ap+ap[a]))<1e-12
            trials+=len(ap)
print('all ordered permutations and each positive count',trials)
X=f['values'];assert X.shape==(25,) and np.all(f['worst'][15:17]==0)
print('z R W0 h AP',f['ap']*100)
for i,(v,low,high) in enumerate(zip(X,*f['ci'])):print(i,round(v,6),round(low,6),round(high,6))
