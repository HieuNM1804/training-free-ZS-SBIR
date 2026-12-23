"""Exact effects of reassigning head addresses on each side of R."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve()
d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):
    return sha256(f.read_bytes()).hexdigest()
b=np.load(d/'role_posnull.npz')
base=np.column_stack((b['a'][0,0],b['extra'][0]))
n=np.column_stack((b['a'][0,1],b['a'][0,1,:,:2]))
boot=np.vstack((np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)))
def describe(key,t):
    u=100*(boot@t)/(boot@n)
    z=np.vstack([u[0],np.quantile(u[1:],[.025,.975],axis=0)]).T
    print(key,' '.join('%.5f [%.5f,%.5f]'%tuple(row) for row in z),(t>0).sum(0))
results={}
print('AP P100 source AP200 P200')
print('native',np.round(base.sum(0)*100/n.sum(0),6))
for name in ['role_reindex','role_reindexshell']:
    f=np.load(d/(name+'.npz'))
    for k in ('ev','sk','ph','ck'):
        assert f[k]==b[k]
    assert f['code']==sha(p.with_name(name+'.py'))
    assert f['body']==sha(p.with_name('role_reindex.py')) and f['rad']==sha(p.with_name('radial.py'))
    assert f['err'].max()<1e-6 and f['stats'][:,0].max()<1e-10
    assert f['mode']==('rank' if name=='role_reindex' else 'shell')
    np.testing.assert_array_equal(n[:,0],f['n'])
    np.testing.assert_array_equal(f['stats'][1],f['stats'][2])
    print(name,f['gpu'],sha(d/(name+'.npz')),f['err'].max(),f['stats'][0],f['stats'][1])
    a=f['sums']
    assert a.shape==(3,25,5) and np.isfinite(a).all() and (a>=0).all() and (a<=n+1e-6).all()
    # O = original, X = reindexed, sketch first. Restore location correspondence.
    ox,xx,xo=a; oo=base
    for key,row in [('OX',ox),('XX',xx),('XO',xo)]:
        print(key,np.round(row.sum(0)*100/n.sum(0),6))
    Q=.5*((ox-xx)+(oo-xo));P=.5*((xo-xx)+(oo-ox))
    np.testing.assert_allclose(Q+P,oo-xx,atol=1e-10)
    for key,effect in [('restore both',oo-xx),('sketch',Q),('photo',P),('sketch-photo',Q-P),
                       ('interaction',oo+xx-ox-xo),('sketch-last',oo-xo),('photo-last',oo-ox)]:
        describe(key,effect)
        results[str(f['mode']),key]=effect
for k in ['restore both','sketch','photo','interaction']:
    describe('rank minus shell '+k,results['rank',k]-results['shell',k])
