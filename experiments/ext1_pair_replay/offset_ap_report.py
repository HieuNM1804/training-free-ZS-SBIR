"""Recheck positive-rank accounting. Bootstrap conditional on the fixed references."""
from pathlib import Path
import numpy as np,hashlib,json
here=Path(__file__).resolve(); d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'offset_ap-plan.md')=='efcbb75549e9974bd34fa171b157274560cde04ad964d4d1a951842a03963b62'
assert sha(d/'offset_ap.npz')=='40aae83e8cb049fc3e6b995796c2c99905aa5915379624f6542506a863beaec0'
r=np.load(d/'offset_ap.npz'); x=r['x']
assert sha(here.with_name('offset_ap.py'))==r['code']
p=d.parent/'ext1-visual-error-audit/results'
assert set(json.loads((p/'zero.json').read_bytes())['tensors'].values())==set(r['inputs'])
z=np.load(p/'zero.npz'); y=z['class_id']; ap=z['ap_p'][:,0]
assert x.shape==(14179,2,29) and np.isfinite(x).all()
assert np.all(x[:,:,9:15]+1e-12>=x[:,:,15:21]) and x[:,:,21:27].max()==0
assert np.abs(1-x[:,:,0]-ap[:,None]).max()<1e-6
print(r['gpu'],'AP error',np.abs(1-x[:,:,0]-ap[:,None]).max(),'max original tie mass',x[:,:,1].max())
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(k,u):
    h=np.bincount(y,weights=u)
    print(k,'%.5f [%.5f, %.5f] %d/25'%(100*u.mean(),*np.quantile(100*(w@h)/(w@n),[.025,.975]),(h>0).sum()))
for i in range(2):
    a=x[:,i];print('support',23+i)
    for j,name in enumerate(['S','P','S-P']):
        for k,f in zip([3,9,15,18],['mass','optimistic','net','reverse']):show(name+' '+f,a[:,k+j])
        show(name+' vs reverse',a[:,15+j]-a[:,18+j])
    show('overlap',a[:,2]);show('S vs P',a[:,15]-a[:,16]);show('S vs S-P',a[:,15]-a[:,17])
