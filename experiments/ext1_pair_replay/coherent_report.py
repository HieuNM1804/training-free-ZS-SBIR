from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'coherent-plan.md')=='89de0354957781048f9079952f2e23763218dc13766d9e8e87b14f233255867f'
r=np.load(d/'coherent.npz');x=r['x'];y=r['y'];e=r['e']
assert r['code']==sha(p.with_name('coherent.py')) and r['err']<1e-5 and x.shape==(2,2500,3)
assert e.min()>0 and e.max()<=12 and (np.bincount(y)==100).all()
print(sha(d/'coherent.npz'),r['gpu'],r['err'],e.min(),e.max())
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);ok=True
for name,a in zip(('F','uniform'),x):
    # Sign-balanced null has E[sign_i sign_j] = -1/11 for any i != j.
    print(name,'original',a.mean(0),'balanced sign control',((12-a)/11).mean(0))
    m=np.bincount(y,weights=a[:,0]-a[:,1])/100
    ci=np.quantile(w@m/25,[.025,.975]);print('gain %.6f [%.6f, %.6f]'%(m.mean(),*ci),(m>0).sum());ok=ok and ci[0]>0
print('gate',ok)
