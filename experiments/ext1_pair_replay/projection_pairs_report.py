from pathlib import Path
import numpy as np, hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'projection_pairs-plan.md')=='736ddfcd839a90f2e6360134dfb0224bc57865cbf6e9fc1e444ba6b0dd6539ad'
load=lambda key:np.load(d/(key+'.npz'))
a=load('ordinal_projection');y=a['y'];b=load('word_collision');s=b['src'];i,j,*_=load('reciprocal')['pairs'].T
assert a['code']==sha(p.with_name('ordinal_projection.py')) and np.all(s[i]==s[j]);r,v=np.unique(s[i],return_inverse=True);assert len(r)==2499 and len(i)==35852
for file in ['mass','pair_cone','mass_order','word_collision']:np.testing.assert_array_equal(y,load(file)['y'])
x=a['ap'][:,:,0].astype(float)*100;pos,neg=(a['shift'][:,0]-a['shift'][:,1]).T;C=b['gl'][r];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);N=np.bincount(C)
for name,t in [('concentration',load('mass')['concentration']),('lower bound reduction',load('pair_cone')['x'][:,2]-load('mass_order')['x'][:,2])]:
    print(name);sign=np.sign(t[i]-t[j]);print('ties',int((sign==0).sum()))
    for key,z in [('AP before',x[:,1]),('AP after',x[:,0]),('AP change',x[:,0]-x[:,1]),('gain positive',pos),('gain negative',neg),('margin',pos-neg)]:
        source=np.bincount(v,sign*(z[i]-z[j]))/np.bincount(v);total=np.bincount(C,source);ci=np.quantile((w@total)/(w@N),[.025,.975]);print(key,'%.7f [%.7f %.7f] %d'%(source.mean(),*ci,(total>0).sum()))
