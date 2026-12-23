from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_priorlead-plan.md')=='aee3e26ec7b550357a25a605e067a87fcea9820c57fbb446ff4136c6727f4e70'
f=np.load(d/'role_priorlead.npz');t=np.load(d/'role_vanish.npz');r=np.load(d/'native_support.npz')
assert f['code']==sha(p.with_name('role_priorlead.py')) and f['ref']==t['ref']==sha(d/'native_support.npz') and f['rm']==t['rm']
a=f['a'];y=r['g'][r['s']];assert a.shape==(5,14179,3) and np.isfinite(a).all()
np.testing.assert_array_equal(a[[0,3],:,:2],t['a'][:2,:,:2])
err=(a[3]-a[4]).mean(0);print(f['gpu'],sha(d/'role_priorlead.npz'),err);assert abs(err[1:]).max()<.0001
h,v,ap=a.transpose(2,0,1);lost=(h[0]>0)&(h[3]==0);n=np.bincount(y)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,x,m=None):
 d=n if m is None else np.bincount(y,m,minlength=25);den=w@d;u=100*(w@np.bincount(y,x,minlength=25))[den>0]/den[den>0]
 print(name,'%.5f [%.5f,%.5f]'%(u[0],*np.quantile(u[1:],[.025,.975])))
show('restore when lead reverted',lost&(h[2]>0),lost);show('restore when rest reverted',lost&(h[1]>0),lost)
for name,R in [('at200',v),('all',ap)]:
 o,b,c,k,_=R;L=(b-o+k-c)/2;S=(c-o+k-b)/2;neg=k<o
 print(name,R.mean(1)*100)
 for lab,V in [('total',k-o),('lead',L),('rest',S),('lead loss',-neg.astype(float)*L),('other loss',-neg.astype(float)*S),('lead-other loss',neg*(S-L)),('lead gain',(~neg)*L),('rest gain',(~neg)*S)]:show(lab,V)
