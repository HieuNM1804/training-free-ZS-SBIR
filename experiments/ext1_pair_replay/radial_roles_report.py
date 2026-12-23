"""Hold out query categories while keeping the photo comparisons fixed."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_roles-plan.md')=='ba6c237f3a1eec2568e755c08f687cde48b3f89fd541a0cadefc9cbf348b14a6'
r=np.load(d/'radial_roles.npz');m=np.load(d/'radial_crossing.npz');g=r['g'];a=r['a'];C=np.arange(25)
assert r['code']==sha(p.with_name('radial_roles.py')) and a.shape==(2,25,17100)
for k in ['photo','sketch','base','g','y','ap']:np.testing.assert_array_equal(r[k],m[k])
assert 0<=a.min()<=a.max()<=1
print(r['gpu'],r['code'],sha(d/'radial_roles.npz'))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)/25
out=np.zeros((2,25,4))
for b in C:
    z=a[:,:,g==b];n=z.shape[2];np.testing.assert_allclose(z.mean(2),.5,atol=1e-12)
    diff=z[0]-z[1];others=C[C!=b]
    for k in (0,1):
        src=others[k::2];test=others[1-k::2];x=z[0,src].mean(0);u=diff[src].mean(0)
        ix=np.argsort(x,kind='stable');w=np.zeros(n);modes=1+n%2
        for h in range(modes):
            i,j=ix[h:h+2*(n//2)].reshape(-1,2).T
            s=np.sign(u[i]-u[j])/modes;w[i]+=s;w[j]-=s
        assert abs(w.sum())<1e-9 and abs(w).max()<=1
        out[k,b]=200*np.stack((diff[test].mean(0),diff[b],u,x))@w/n
for title,t in [('even',out[0]),('odd',out[1]),('both',out.mean(0))]:
    for key,v in zip(['outside','own','fit','baseline','outside minus own'],[*t.T,t[:,0]-t[:,1]]):
        print(title,key,'%.6f [%.6f,%.6f] %d/25'%(v.mean(),*np.quantile(B@v,[.025,.975]),sum(v>0)))
