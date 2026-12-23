"""Development-only paired comparisons. Mask queries only for sensitivity estimates."""
from pathlib import Path
from itertools import combinations
import numpy as np

d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
def data(k):
    return np.load(d/(k+'.npz'))
r=data('native_support');g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
names=data('radial_loss')['names']
b=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
np.testing.assert_array_equal(y,b['class_id'])
np.testing.assert_array_equal(y,data('radial')['y'])
np.testing.assert_array_equal(s,data('radial')['src'])
np.testing.assert_array_equal(y,data('radial_loss')['y'])
assert (len(g),len(y),len(n))==(17100,14179,25)
def old(k):
    a=np.load(d.parent/'ext1-visual-error-audit/results'/(k+'.npz'))
    np.testing.assert_array_equal(y,a['class_id'])
    return a['ap_p']
methods={'fixed0':old('zero'),'R':data('radial')['a'][3],'B1':r['B'],'W0':r['W'],
         'product':b['product'],'N':r['N'],'union':data('support_split')['union'],
         'D':data('role_prior')['D'],'article':data('slot_support')['x'],
         'posterior':data('refine_control')['x'],'measure':data('refine_measure')['x']}
ma={k:100*v[:,:2].astype(float) for k,v in methods.items()}
for k,V in ma.items():
    assert np.isfinite(V).all() and V.shape==(14179,2)
    print('%-12s mAP %9.5f  P@100 %9.5f'%(k,*V.mean(0)))
A={k:np.bincount(y,V[:,0]) for k,V in ma.items()}
C={k:v/n for k,v in A.items()}
tags=['R','B1','W0','product','union','D','article','posterior','measure']
print('class count',' '.join(tags),'measure-product contribution_ap')
v=A['measure']-A['product']
for j in np.argsort(-v):
    print('%-14s %3d'%(names[j],n[j]),' '.join('%6.2f'%C[k][j] for k in tags),
        '%+7.3f %+7.3f'%(v[j]/n[j],v[j]/len(y)))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for k in ['measure','article','D']:
    z=A[k]-A['product'];ix=np.argsort(-z)
    def study(show):
        t=z*show;w=n*show;num=boot@t;den=boot@w;ok=den>0
        lo,hi=np.quantile(num[ok]/den[ok],[.025,.975])
        print('%s vs product, %d classes %+.5f [%.5f, %.5f] wins %d'%(k,sum(show),t.sum()/w.sum(),lo,hi,sum(t>0)))
    print('largest two',*names[ix[:2]],'contribution %.5f'%(z[ix[:2]].sum()/len(y)))
    study(n>0);study(~np.isin(np.arange(25),ix[:2]))
    for drop in (1,2,3):
        dx=np.array(list(combinations(range(25),drop)))
        z1=(z.sum()-z[dx].sum(1))/(n.sum()-n[dx].sum(1))
        print('leave %d classes out [%.5f, %.5f] all %d subsets'%(drop,z1.min(),z1.max(),len(z1)))
    print('macro mean/median delta %.5f %.5f'%((z/n).mean(),np.median(z/n)))
z=ma['measure']-ma['product']
for j in (0,1):
    t=np.bincount(y,z[:,j]/np.bincount(s)[s]);w=np.bincount(y,1/np.bincount(s)[s])
    np.testing.assert_allclose(w,100)
    print('source balanced product diff',j,round(t.sum()/w.sum(),5),np.round(np.quantile((boot@t)/(boot@w),[.025,.975]),5))
print('all galleries intact, paired class bootstrap 5000 seed 42')
