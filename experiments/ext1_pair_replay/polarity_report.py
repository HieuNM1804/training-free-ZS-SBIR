from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'polarity.npz';R=np.load(f)
assert sha(f)=='6308ef2e3d74b359f4a812f6ea2da4da124d3bfb24e8c96f56cfa183a0266da9'
assert R['code']==sha(here.with_name('polarity.py')) and R['ref']==sha(d/'head_pairs.npz')
assert R['err']<1e-5 and R['cache'][0]==np.load(d/'paired_choice.npz')['cache']
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(k,v):print(k,*[round(float(x),8) for x in [v[0],*np.quantile(v[1:],[.025,.975])]])
tail=d/'polarity_tail.npz';extra=np.load(tail)
assert sha(tail)=='ec29e6e0829ea1ff1c530f417d7d7fdd1e0d0c24f3fd76f189591dd0fbf6d7a0' and extra['code']==sha(here.with_name('polarity_tail.py'))
assert extra['ref']==R['ref'] and np.array_equal(extra['cache'],R['cache'])
for j in range(2):
    a=R['sketch'][:,j];ctrl=np.load(d/'head_pairs.npz')['sketch'][:,j]
    assert np.array_equal(a[:,[0,11]],ctrl[:,[0,7]])
    assert np.allclose(a[:-3,1],ctrl[:-3,1])
    print('delta last three wins',abs(a[-3:,11:]-extra['sketch'][:,j,11:]).max())
    a[-3:]=extra['sketch'][:,j]
    assert np.allclose(a[:,[0,1,11]],ctrl[:,[0,1,7]])
    ok=a[:,0]>0;y=z['class_id'][ok];t=a[ok,1:]/a[ok,:1]
    u=np.stack([(W@np.bincount(y,weights=x))/(W@np.bincount(y)) for x in t.T])
    print('tolerance',j);show('ab',u[1]);show('win positive',u[12])
    for k in (4,7):show('ab vs rotation',u[1]-u[k])
    for k in (0,3,5,8):show('win vs '+str(k),u[12]-u[10+k])
    for k in (1,4,7):assert np.max(abs(t[:,k+1]+t[:,k+2]-2*t[:,k]-t[:,0]))<1e-9
