"""Rank the exact Ext-1 deficits, then condition a separate replay on those errors."""
import hashlib, json
from pathlib import Path
import numpy as np

HERE = Path(__file__)
BASE = HERE.resolve().parents[2]/'docs/results'
D = BASE/'ext1-pair-replay'
A = BASE/'ext1-visual-error-audit/results'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
boot = np.random.default_rng(42).multinomial(25,np.full(25,1/25),5000)

def report(key,num,den):
    est = num.sum()/den.sum()
    lo,hi = np.quantile((boot@num)/(boot@den),[.025,.975])
    print(f'{key:26s} {est:8.4f} [{lo:.4f}, {hi:.4f}]')

for mode,seen in [('recorded',4096), ('zero',0)]:
    p = A/(mode+'.npz')
    m = json.loads(p.with_suffix('.json').read_bytes())
    assert m['seen']==seen and m['split']=='sketchy_1' and sha(p)==m['sha256']
    with np.load(p) as a:
        y = a['class_id']
        assert len(y)==14179 and len(a['photo_class'])==17100
        assert np.array_equal(y,a['photo_class'][a['source_id']])
        loss = a['loss'].sum(1)[:,[2,1,0,3,4]]
        np.testing.assert_allclose(loss.sum(1),1-a['ap_p'][:,0],atol=1e-6,rtol=0)
        amounts = np.zeros((25,5))
        np.add.at(amounts,y,loss)
        n = np.bincount(y)
        print(mode,'mAP',100*a['ap_p'][:,0].mean(dtype=float))
        for j in np.argsort(-amounts.sum(0)):
            report('ABCD?'[j]+' points',100*amounts[:,j],n)
            report('ABCD?'[j]+' % loss',100*amounts[:,j],amounts.sum(1))
        report('C minus D points',100*(amounts[:,2]-amounts[:,3]),n)
raw = json.loads((D/'replay-ext1.json').read_bytes())
assert raw['code']==sha(HERE.with_name('replay.py')) and raw['seen']==0 and raw['split']=='sketchy_1'
t = np.array([raw['42'],raw['43']])
np.testing.assert_allclose(t[:,:,:,0].sum(2),np.tile(amounts.sum(1),(2,1)),atol=1e-8,rtol=0)
print('max per-group MC error vs exact, points',100*abs(t[:,:,:,0].sum(1)-amounts.sum(0)).max()/n.sum())
for j in range(4):
    z = t[:,:,j].mean(0).T
    print('ABCD'[j], 'seed-specific rates',np.round(100*t[:,:,j].sum(1)[:,1:]/t[:,:,j].sum(1)[:,:1],2))
    for name,f in zip(raw['fields'][1:],z[1:],strict=True):
        report(name,100*f,z[0])
    report('early gallery - query pp',100*(z[4]-z[3]),z[0])
    report('only gallery pts',100*z[7],n)
    report('only query pts',100*z[6],n)
    report('neither pts',100*z[8],n)
    report('other photo - sketch pp',100*(z[2]-z[1]),z[0])

r = json.loads((D/'replay-check.json').read_bytes())
assert r['code']==sha(HERE.with_name('reverse.py'))
assert all(r[k]==raw[k] for k in ('sketch','photo','split','seen'))
for key in ('query','gallery','both'):
    (a,fix),(b,harm) = np.array(r[key]).transpose(0,2,1)
    np.testing.assert_allclose(a,amounts.sum(1),atol=1e-8,rtol=0)
    reweight = (a-fix)-(b-harm)
    print('Earlier',key,'mAP',100*(1-b.sum()/n.sum()))
    for label,v in [('fixed',fix),('introduced',harm),('retained reweight',reweight),('net',a-b)]:
        report(label,100*v,n)
