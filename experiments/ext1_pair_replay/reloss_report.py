"""Compare the three archived readouts using a common error partition."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'reloss-plan.md')=='ce09f4a1251403d2dce9f32ff2c7c2fb2f1ff28e0a91d6bfd8ee4f71859c19f8'
r=np.load(d/'reloss.npz');x=r['x'].astype(float);f=r['flow'].astype(float)
assert r['code']==sha(here.with_name('reloss.py'))
assert r['bl']==sha(here.with_name('ref_bilinear.py'))
assert r['ref']==sha(d/'coverage.npz') and r['cache']==np.load(d/'coverage.npz')['cache']
assert (x>=0).all() and (f>=0).all() and (f[...,0]>=f[...,1]).all()
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];g=np.load(d/'root_rank.npz')['x']
ap=np.stack([z['ap_p'][:,0],g[:,2,0],g[:,0,0]])
e=abs(1-x.sum(-1)-ap);print('max error',e.max(),'SHA',sha(d/'reloss.npz'));assert e.max()<1e-6
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def boot(a):return 100*(W@np.bincount(y,weights=a))/(W@np.bincount(y))
def show(tag,t):print(tag,'%.5f [%.5f, %.5f]'%(t[0],*np.quantile(t[1:],[.025,.975])))
print('seed sums 15 8 9-14 7 0 1-6 16');groups=[[15],[8],list(range(9,15)),[7],[0],list(range(1,7)),[16]]
print(np.stack([100*x.mean(2)[...,m].sum(-1) for m in groups],-1).round(4))
t=x.mean(0);u=f.mean(0);v=t[0].mean(0)*100
print('old bins',[round(float(v[m].sum()),4) for m in [[9,11,13,15],[8,10,12,14],[0,2,4,6],[1,3,5,7],[16]]])
assert sha(d/'reloss.npz')=='b6e93e7b0da1e58e5145f53f2f5d4afb3b426660d485647505be616fd0b92d1d'
for a,b in [(1,2),(0,1),(0,2)]:
    print('from',a,'to',b)
    diff=t[a]-t[b];tot=boot(diff.sum(1));show('total',tot)
    for m in groups:show(str(m),boot(diff[:,m].sum(1)))
    show('dominance',2*boot(diff[:,15])-tot)
    for bit in (1,2,4):
        part=boot(diff[:,[j for j in range(8,16) if j&bit]].sum(1));show('redraw '+str(bit),part);show('contrast',2*part-tot)
    good=boot(u[a,:,b,0]);bad=boot(u[b,:,a,0]);show('fixed',good);show('new',bad);show('survivors',tot-good+bad)
    show('wide fixed %',100*boot(u[a,:,b,1])/good);show('wide new %',100*boot(u[b,:,a,1])/bad)
print('Exploratory checks, no change to the locked test')
A=t[1]-t[2];base=t[1]
for bit in [1,2,4,7]:
    m=[j for j in range(8,16) if not j&bit];v=A[:,m].sum(1);basev=base[:,m].sum(1)
    w=A[:,[j for j in range(8,16) if j&bit==bit]].sum(1)
    print('redraw mask',bit,'source correct redraw wrong')
    show('delta',boot(v));show('percent of prior loss',100*boot(v)/boot(basev));show('delta vs source and redraw correct',boot(v-w))
    byclass=np.bincount(y,weights=v)/np.bincount(y);loo=100*(v.sum()-np.bincount(y,weights=v))/(len(y)-np.bincount(y))
    print('positive classes',int((byclass>0).sum()),'leave a class out',np.round([loo.min(),loo.max()],5))
    for seed,h in enumerate(x):
        vv=(h[1]-h[2])[:,m].sum(1)
        print('seed',142+seed,'mean',round(100*vv.mean(),5))
    if bit==7:
        other=base[:,15];show('vs correct relative pp',100*(boot(v)/boot(basev)-boot(w)/boot(other)))
