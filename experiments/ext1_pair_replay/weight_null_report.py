from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda f:sha256(f.read_bytes()).hexdigest()
assert sha(d/'weight_null-plan.md')=='2f6bd24d9772a3a954fcf22a417d5cbf0c33683d439664d7ad5ccde72b26b6bf'
r=np.load(d/'weight_null.npz');m=np.load(d/'radial.npz');a=r['a'].astype(float);y=r['y'];s=r['s']
for k,h in [('code','weight_null'),('base','radial'),('axis','radial_axis')]:assert r[k]==sha(p.with_name(h+'.py'))
for k in ['sketch','photo','evaluator','y']:np.testing.assert_array_equal(r[k],m[k])
np.testing.assert_array_equal(s,m['src']);np.testing.assert_array_equal(a[0],m['a'][3]);assert a.shape==(4,14179,3) and r['err']<2e-5
print(r['gpu'],r['code'],sha(d/'weight_null.npz'),r['err'])
W=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);wt=1/np.bincount(s)[s];tags=['R','M','I','query']
def stat(name,v,w=np.ones(len(y))):
    t=np.bincount(y,v*w);n=np.bincount(y,w);l,h=np.quantile(100*(W@t)/(W@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(name,100*t.sum()/n.sum(),l,h,sum(t>0)));return l>0
for j,tag in enumerate(tags):print(tag,'mAP P100 source',*(100*a[j,:,:2].mean(0)),100*np.average(a[j,:,2],weights=wt))
ok=[]
for j in [0,2,3]:
    for k,key in enumerate(['AP','P100','source']):
        pos=stat('M minus '+tags[j]+' '+key,a[1,:,k]-a[j,:,k],wt if k==2 else np.ones(len(y)))
        if j<3 and k==0:ok.append(pos)
for tag in ['zero','recorded']:
    q=np.load(d.parent/'ext1-visual-error-audit/results'/(tag+'.npz'));np.testing.assert_array_equal(q['class_id'],y);ok.append(stat('M minus '+tag,a[1,:,0]-q['ap_p'][:,0]))
b=np.load(d.parent/'fixed-prefix-routing/results/explicit-sketchy_1.npz');np.testing.assert_array_equal(b['class_id'],y);np.testing.assert_array_equal(b['source_id'],s)
stat('M minus B1',a[1,:,0]-b['explicit_b1'][:,0]);print('keep',all(ok) and a[1,:,0].mean()>=max(.7139,.02+a[0,:,0].mean()))
