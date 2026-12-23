from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:sha256(t.read_bytes()).hexdigest()
assert sha(d/'paired_matched-plan.md')=='8a6ea9fbde423ab6cb301089e1a659c9fee6c0c968c6b593bdbeaf869c553faa'
r=np.load(d/'paired_matched.npz');m=np.load(d/'paired_inversions.npz');s=r['s'];y=r['y'];x=r['x'].astype(float)/2048;ap=r['ap']
assert x.shape==(71704,2,4,2) and r['err']<1e-5 and r['code']==sha(p.with_name('paired_matched.py'))
for k in ['g','s','y','photo','sketch','base','tokens']:np.testing.assert_array_equal(r[k],m[k])
np.testing.assert_allclose(ap,m['ap'],rtol=0,atol=4e-7)
i,j=r['pairs'].T.astype(int);assert np.all((i!=j)&(s[i]==s[j]))
assert len(set(zip(i,j)))==sum(np.bincount(s)**2)-len(s)==len(i)
assert x.min()>=0 and x.max()<=1 and (x[...,1]<=x[...,0]).all()
print(r['gpu'],r['code'],sha(d/'paired_matched.npz'));print('mAP',100*ap.mean(0),'max',abs(ap-m['ap']).max(0))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);loss=1-ap[:,0];gap=abs(ap[i]-ap[j]).max(1)
for bound in [.05,.025,1.]:
    mask=gap<=bound;ii=i[mask];c=y[ii];draw=np.unique(ii);wt=1/np.bincount(s[ii])[s[ii]];den=B@np.bincount(c,wt,minlength=25)
    print('limit pairs sources sketches percent loss',bound,len(ii)//2,len(np.unique(s[ii])),len(draw),100*loss[draw].sum()/loss.sum())
    assert den.min()>0;assert np.allclose(np.average(ap[ii]-ap[j[mask]],weights=wt,axis=0),0)
    def stat(tag,h):
        t=np.bincount(c,wt*h,minlength=25);lo,hi=np.quantile(100*(B@t)/den,[.025,.975]);print('%s %.5f [%.5f,%.5f] %d/25'%(tag,100*t.sum()/wt.sum(),lo,hi,sum(t>0)));return lo

    print('mean AP gap',100*np.average(abs(ap[ii]-ap[j[mask]]),axis=0,weights=wt))
    for k,title in enumerate(['ordered','strict']):
        v=x[mask,:,:,k];print(title,'seed effects pp',100*np.average(v[:,:,0]-v[:,:,1],weights=wt,axis=0))
        z=v.mean(1);orig,redraw,new,changed=z.T
        for tag,h in zip(['original','redraw','other photos','other photos redraw'],z.T):stat(tag,h)
        da=orig-redraw;db=new-changed
        low=stat('sketch effect',da);stat('after replacing photos',db);stat('interaction',da-db)
        low2=stat('after minus half before',db-.5*da);print('majority',min(low,low2)>0)
