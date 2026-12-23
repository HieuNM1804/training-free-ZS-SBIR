from pathlib import Path
from hashlib import sha256
from itertools import permutations
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_groupnull-plan.md')=='1a6ea370859b5e0b8bf98b35973d84998c0803ac03cadd79b08253ed131b5b64'
f=np.load(d/'role_anova.npz');x=f['x'];n=f['n'];r=np.load(d/'native_support.npz');g=r['g'];s=r['s']
np.testing.assert_array_equal(n,np.bincount(g[s]));m=np.bincount(g[np.unique(s)]);assert (m==100).all()
print('reference',sha(d/'role_anova.npz'))
for labels in [[0,0,1,1,1,2],[0,1,0,1,2,0,2],[0,0,1,2,3]]:
 N=len(labels);L=np.array(labels);Z=np.eye(max(labels)+1)[L];A=np.eye(N)-Z@np.linalg.pinv(Z);H=np.random.default_rng(7).normal(size=(N,9))
 h=np.mean([np.square(A@H[list(t)]).sum() for t in permutations(range(N))]);null=(N-Z.shape[1])/(N-1)*np.square(H-H.mean(0)).sum()
 np.testing.assert_allclose(h,null,rtol=1e-12)
print('5880 permutations OK')
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(tag,u):print(tag,round(u[0],5),np.round(np.quantile(u[1:],[.025,.975]),5))
rat=[];dif=[]
for a,tag in zip(x,['z','B1','R']):
 c,b,w=a.sum((2,3)).T;null=(n-m)/(n-1)*(b+w)
 def points(u):return 100*(W@u)/(W@n)
 stat(tag+' expected cost',points(null));dif.append(points(null-w));stat(tag+' decrease',dif[-1]);rat.append(100*(W@(null-w))/(W@null));stat(tag+' relative %',rat[-1]);print('positive classes',sum(null>w))
stat('R minus z, points',dif[2]-dif[0]);stat('R minus z, relative pp',rat[2]-rat[0]);delta=x[2,:,2]-x[0,:,2]
stat('z gain over R within, average positive',points(delta[:,0,:].sum(1)));stat('z gain over R within, positive dependent',points(delta[:,1,:].sum(1)));stat('triple',points(delta[:,1,1]))
