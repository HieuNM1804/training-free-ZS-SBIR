"""Replay and bound descriptive attribution using the saved endpoints."""
from pathlib import Path
from itertools import permutations
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:sha256(f.read_bytes()).hexdigest()
m=np.load(d/'mass.npz');y=m['y'];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
F=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['ap_p'][:,0]
G=1-np.load(d/'gram_common.npz')['x'][2].sum(1);M=m['ap'][:,0,0]
def read(stem):
    f=np.load(d/(stem+'.npz'))
    for key,name in [('code',stem),('bl','ref_bilinear'),('source','mass'),('score','avnull')]:
        assert f[key]==sha(p.with_name(name+'.py')),key
    assert f['cache']==m['cache'] and f['evaluator']==m['evaluator']
    print(stem,f['gpu'],f['code'],sha(d/(stem+'.npz')))
    return f['x']
x=read('mass_pairs');n=np.load(d/'mass_pairs.npz')['sizes'];a=np.load(d/'word_collision.npz');idx=a['src'];lab=a['gl'][idx]
np.testing.assert_array_equal(y,lab)
assert x.shape==(25,2,3,4) and x.min()>=0 and x.max()<=1
for k in range(25):
    g,c=np.unique(idx[y==k],return_counts=True);s=c.sum()
    np.testing.assert_array_equal(n[k],[s,len(g),(s*s-c@c)//2])
print('sketch sources pairs',n.sum(0));print('distinct source pairs',(n[:,1]*(n[:,1]-1)//2).sum())
assert (x[:,:,:,2]<=x[:,:,:,1]+1e-10).all()
assert (x[:,:,:,2]<=x[:,:,:,0]+1e-10).all()
passed=True
for i,mode in enumerate(['cosine','rank']):
    print(mode,'F Gram moment in rows, paired one-way both ties in columns')
    print(x[:,i].mean(0)*100)
    for j,b in enumerate(['F','Gram']):
        for k,name in enumerate(['paired','one way','both']):
            z=(x[:,i,2,k]-x[:,i,j,k])*100
            lo,hi=np.quantile((w@z)/25,[.025,.975]);print('%s %s %+.5f [%+.5f,%+.5f] %d/25'%(b,name,z.mean(),lo,hi,sum(z>0)))
            if k==0:passed=passed and lo>0
print('gate',bool(passed))
