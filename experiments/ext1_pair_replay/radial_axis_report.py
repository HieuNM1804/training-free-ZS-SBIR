"""Weight-only prediction against out-of-class sketch response and rank."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:sha256(x.read_bytes()).hexdigest()
assert sha(d/'radial_axis-plan.md')=='d0d9014ce417bcd303148da6a80f2db07b5d8f2edff8838d56c6ecba2484ba30'
r=np.load(d/'radial_axis.npz');m=np.load(d/'radial_roles.npz');a=m['a'];g=r['g'];C=np.arange(25);X=r['x'];Q=r['qu']
assert r['code']==sha(p.with_name('radial_axis.py')) and r['base']==sha(p.with_name('radial.py'))
for key in ['base','y','g','sketch','photo']:np.testing.assert_array_equal(m[key],r[key])
print(r['gpu'],r['code'],sha(d/'radial_axis.npz'));print('axis overlaps',r['uu']);print('mean query cos',Q.mean(0))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)/25
res=[]
for b in C:
 z=a[:,:,g==b];others=C[C!=b];Z=X[g==b];U=Z[:,25:];xx=[]
 for j in [others,[b]]:
    c=Z[:,j].mean(1);fit=U*Q[j].mean(0);rank=z[1,j].mean(0)
    xx.extend([1-(c[:,None]-fit).var(0)/c.var(),np.corrcoef(rank,fit.T)[0,1:],np.corrcoef(c,fit.T)[0,1:]])
 vals=[]
 for k in (0,1):
    src=others[k::2];test=others[1-k::2];x=z[0,src].mean(0);v=(z[0,test]-z[1,test]).mean(0);ix=np.argsort(x,kind='stable');n=len(ix);w=np.zeros_like(U);modes=1+n%2
    for h in range(modes):
        i,j=ix[h:h+2*(n//2)].reshape(-1,2).T;s=np.sign(U[j]-U[i])/modes;w[i]+=s;w[j]-=s
    vals.append(200*v@w/n)
 res.append(xx+[np.mean(vals,0)])
for k,t in zip(['var','rank','cos','own var','own rank','own cos','pred drop'],np.array(res).transpose(1,0,2)):
 for name,v in zip(['M','I','M0','B','M-I'],[*t.T,t[:,0]-t[:,1]]):print(k,name,'%.6f [%.6f,%.6f] %d/25'%(v.mean(),*np.quantile(B@v,[.025,.975]),sum(v>0)))
