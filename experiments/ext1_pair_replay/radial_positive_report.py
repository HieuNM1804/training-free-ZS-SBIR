"""Evaluate the positive role of the same matched photos as in radial_roles."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:sha256(x.read_bytes()).hexdigest()
assert sha(d/'radial_positive-plan.md')=='cdbda0b6e5b3d91a57e59cc3e6023e1ec7d209f0798f28fa5c84be49f8b729fc'
m=np.load(d/'radial_positive.npz');r=np.load(d/'radial_roles.npz');a=r['a'];g=r['g'];C=np.arange(25);v=m['a'];nq=np.bincount(m['y'])
assert sha(p.with_name('radial_positive.py'))==m['code'] and v.shape==(2,17100,2)
for key in ['ap','base','photo','sketch','g','y']:np.testing.assert_array_equal(m[key],r[key])
np.testing.assert_allclose(np.average(v[:,:,1],axis=1,weights=nq[g]/np.bincount(g)[g]),m['ap'].mean(0),atol=1e-12)
print(m['gpu'],m['code'],sha(d/'radial_positive.npz'));print('AP',100*m['ap'].mean(0))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)/25
out=np.zeros((2,25,2,2));check=np.zeros((2,25))
for b in C:
    z=a[:,:,g==b];n=z.shape[2];dif=z[0]-z[1];others=C[C!=b];delta=v[1,g==b]-v[0,g==b]
    for k in (0,1):
        src=others[k::2];x=z[0,src].mean(0);u=dif[src].mean(0)
        ix=np.argsort(x,kind='stable');w=np.zeros(n);modes=1+n%2
        for h in range(modes):
            i,j=ix[h:h+2*(n//2)].reshape(-1,2).T
            s=np.sign(u[i]-u[j])/modes;w[i]+=s;w[j]-=s
        check[k,b]=200*dif[b]@w/n
        out[k,b]=100*np.stack((1+w,1-w))@delta/n
np.testing.assert_allclose(check.mean(),1.619648,atol=1e-6)
for title,t in [('even',out[0]),('odd',out[1]),('both',out.mean(0))]:
    for name,z in zip(['wins','precision'],t.transpose(2,1,0)):
        for key,h in [('more',z[0]),('less',z[1]),('diff',z[0]-z[1])]:
            print(title,name,key,'%.6f [%.6f,%.6f] %d/25'%(h.mean(),*np.quantile(B@h,[.025,.975]),sum(h>0)))
