"""Check replay versus stored controls and summarize both retrieval depths."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_visualdepth.npz');r=np.load(d/'radial.npz');m=np.load(d/'mass_swap.npz')
assert sha(d/'role_visualdepth-plan.md')=='053af52c9de77091535a3c5ffa8d3123e9cad12c12ab278cec4ac9d2863f2527'
assert f['code']==sha(p.with_name('role_visualdepth.py')) and f['rad']==sha(p.with_name('radial.py'))
assert f['ev']==r['evaluator'] and f['err']<1e-6 and f['photo']==r['photo'] and f['sketch']==r['sketch']
n=f['n'];y=r['y'];np.testing.assert_array_equal(n,np.bincount(y));np.testing.assert_array_equal(y,m['y'])
A=f['sums']*100
assert A.shape==(3,25,4) and (A>=0).all() and (A<=100*n[None,:,None]+.01).all()
old=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
np.testing.assert_array_equal(y,old['class_id'])
print(f['gpu'],sha(d/'role_visualdepth.npz'),f['err'])
print('fixed0 mAP, GG minus fixed0',old['ap_p'][:,0].astype(float).mean()*100,A[0,:,0].sum()/n.sum()-old['ap_p'][:,0].astype(float).mean()*100)
print('mAP P100 mAP200 P200')
for k,a,v in zip('GCR',A,[m['ap'][0,0],r['a'][1],r['a'][3]]):
    np.testing.assert_allclose(a[:,0]/n,100*np.bincount(y,v[:,0])/n,rtol=0,atol=.005)
    print(k,' '.join('%.6f'%x for x in a.sum(0)/n.sum()))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print('gain, CI95, positive classes, median, worst mean over 20 classes')
for i,j in [(1,0),(2,0),(2,1)]:
    t=(A[i]-A[j])[:,[0,2]]
    for k,u in zip(('all','200','200-all'),[t[:,0],t[:,1],t[:,1]-t[:,0]]):
        lo,hi=np.quantile((boot@u)/(boot@n),[.025,.975]);c=u/n
        print('GCR'[i]+'-'+'GCR'[j],k,'%+.5f [%.5f,%.5f] %d %.5f %.5f'%(u.sum()/n.sum(),lo,hi,(c>0).sum(),np.median(c),np.sort(c)[:20].mean()))
