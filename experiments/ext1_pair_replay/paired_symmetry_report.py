from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:sha256(t.read_bytes()).hexdigest()
assert sha(d/'paired_symmetry-plan.md')=='6822afd392356ad451a4474eff4ef58976628eeade11e46f824cd1f2b307e29f'
r=np.load(d/'paired_matched.npz');m=np.load(d/'paired_inversions.npz');s=r['s'];y=r['y'];x=r['x'].astype(float)/2048;ap=r['ap']
assert x.shape==(71704,2,4,2) and r['err']<1e-5 and r['code']==sha(p.with_name('paired_matched.py'))
for k in ['g','s','y','photo','sketch','base','tokens']:np.testing.assert_array_equal(r[k],m[k])
np.testing.assert_allclose(ap,m['ap'],rtol=0,atol=4e-7)
i,j=r['pairs'].T.astype(int);assert np.all((i!=j)&(s[i]==s[j]))
assert len(set(zip(i,j)))==sum(np.bincount(s)**2)-len(s)==len(i)
assert x.min()>=0 and x.max()<=1 and (x[...,1]<=x[...,0]).all()
print(r['gpu'],r['code'],sha(d/'paired_matched.npz'));print('mAP',100*ap.mean(0),'max',abs(ap-m['ap']).max(0))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);loss=1-ap[:,0];gap=abs(ap[i]-ap[j]).max(1)
key=i*len(y)+j;ix=key.argsort();rev=ix[np.searchsorted(key[ix],j*len(y)+i)]
assert (i==j[rev]).all() and (j==i[rev]).all()
L,R=loss[i],loss[j];deg=np.bincount(i)[i]
for bound in [1.,.05,.025]:
    mask=(gap<=bound)&(i<j);c=y[i[mask]];k=s[i[mask]];print('limit',bound,'pairs',len(k))
    for tag,wt in [('query',1/deg[mask]),('source',1/np.bincount(k)[k])]:
        def show(name,z,v=L+R):
            num=np.bincount(c,wt*z[mask],minlength=25);den=np.bincount(c,wt*v[mask],minlength=25)
            lo,hi=np.quantile(100*(B@num)/(B@den),[.025,.975]);print(tag,name,'%.5f [%.5f,%.5f] %d/25'%(100*num.sum()/den.sum(),lo,hi,sum(num>0)))
        for a in [0,2]:
            d=x[:,:,a,0]-x[:,:,a+1,0];f=d.mean(1);g=f[rev];label='original' if not a else 'replaced'
            total=L*f+R*g;even=(L+R)*(f+g)*.5;odd=(L-R)*(f-g)*.5
            np.testing.assert_allclose(total,even+odd,atol=1e-12)
            if not a:show('unweighted',f+g,np.full(len(i),2.))
            for name,val in [('total',total),('symmetric',even),('asymmetry',odd),('odd-even',odd-even)]:show(label+' '+name,val)
            if not a and bound==1 and tag=='query':
                w=loss*(np.bincount(s)[s]>1);direct=m['x'][:,:,0,2]-m['x'][:,:,1,2]
                print('direct seeds',100*np.average(d,0,weights=L/deg),'previous seeds',100*np.average(direct,1,weights=w))
                np.testing.assert_allclose(np.dot(wt,total[mask])/w.sum(),np.average(f,weights=L/deg),atol=1e-13)
