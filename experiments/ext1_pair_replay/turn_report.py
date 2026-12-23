"""Paired class bootstrap on frozen Ext-1 predictions."""
from pathlib import Path
import hashlib,json,numpy as np
here=Path(__file__).resolve();root=here.parents[2];d=root/'docs/results/ext1-pair-replay';old=d.parent/'ext1-visual-error-audit/results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'mvp-turn.npz';v=np.load(f);meta=json.loads(f.with_suffix('.json').read_bytes())
assert meta['split']=='sketchy_1' and meta['seen']==0 and sha(f)==meta['sha256']
for k,h in meta['sources'].items():
    assert sha(root/k)==h,k
ap=v['ap_p'][:,0].astype(float);assert np.isfinite(ap).all() and ap.shape==(14179,)
assert sha(f)=='fe3a8bc773d06111f302b3c3a38f3f67ffee5638d0fde7771667c8241e60361d'
assert sha(d/'turn-plan.md')=='fb468b6c1f6fc4e91f987ba53cbfc3e4146b1bafd63229e1b009ec409cddfbc7'
assert meta['frozen'][0]['branch']=='research/sketch-principal-transport'
assert meta['commit']=='e04f01ef40504c31c564b8cfdf6853175ac83488'
a=np.load(d/'root_rank.npz');assert meta['frozen'][0]['cache']==a['cache']
assert np.max(abs(v['diag'][:,1]-a['eig'][:,1]))<1e-8 and v['diag'][:,2].max()<1e-9
assert len(v['photo_class'])==17100
out=v['ap_p'].astype(float);y=v['class_id'];assert np.allclose(out.mean(0),meta['ap_p'])
print('mAP P100',out.mean(0)*100,'max residual',v['diag'][:,2].max())
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
passed=bool(ap.mean()>=.7139)
def compare(name,base):
    diff=(out-base)*100
    for j in (0,1):
        g=np.bincount(y,diff[:,j]);lo,hi=np.quantile((boot@g)/(boot@np.bincount(y)),[.025,.975])
        print(name,('AP','P100')[j],np.round([base[:,j].mean()*100,diff[:,j].mean(),lo,hi],5),int((g>0).sum()))
        if j==0:ok=lo>0
    return ok
for mode in ['zero','recorded']:
    path=old/(mode+'.npz');ref=json.loads(path.with_suffix('.json').read_bytes());z=np.load(path)
    assert ref['split']=='sketchy_1' and ref['sha256']==sha(path)
    for k in ('query_index','source_id','class_id','photo_class'):assert np.array_equal(z[k],v[k]),k
    if mode=='zero':
        assert ref['tensors']==meta['inputs'] and ref['coverage']==meta['coverage'] and ref['checkpoint']==meta['checkpoint']
    passed &= compare(mode,z['ap_p'].astype(float))
for j,name in [(0,'original'),(2,'global')]:passed &= compare(name,a['x'][:,j].astype(float))
print('gate',bool(passed))
