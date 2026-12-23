"""Same source redraw and class controls for the frozen two-way probe."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve()
d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_quadsibling-plan.md')=='0a69a5e4257d9a0593b0f66ffe307ec5a9b86dc2226dea080d2f22ca43a615ca'
f=np.load(d/'role_quadsibling.npz')
for k,v in [('code','role_quadsibling'),('qp','role_quadpath'),('rb','role_bridge')]:
    assert f[k]==sha(p.with_name(v+'.py'))
a=f['a']*100
assert a.shape==(3,2,26,3,2) and ((a>=0)&(a<=100)).all()
assert 0<int(f['count'])<=131072 and np.all(a[1,1,:,0,0]==0)
print(f['gpu'],int(f['count']),sha(d/'role_quadsibling.npz'))
def show(s,x): print(s,'%.5f [%.5f,%.5f]'%(x[0],min(x[1:]),max(x[1:])))
for j,kind in enumerate(('cos','logz')):
    for i,key in enumerate(('native_pre','native_post','fixed_pre')):
        print(kind,key,'original/redraw/class assignment and both',np.round(a[i,j,0].flatten(),5))
    b=a[0,j,:,:,0]
    gap=b[:,2]-b[:,1]
    show('baseline gap',gap)
    for i,change in enumerate(('mlp','fixed'),1):
        v=a[i,j,:,:,0]-b
        show(change+' redraw',v[:,1]);show(change+' class',v[:,2])
        show(change+' redraw minus quarter',v[:,1]-.25*gap)
        print('passes',bool((v[:,1:]>0).all() and v[0,1]>=.25*gap[0]))
for i in (1,2):
    v=a[i,:,:,:,0]-a[0,:,:,:,0]
    for j in (1,2):show('logz-cos %d %d'%(i,j),v[1,:,j]-v[0,:,j])
