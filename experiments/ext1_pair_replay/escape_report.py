"""Signed first-hit sensitivity of the frozen reader. No descriptors or scores."""
from pathlib import Path
import hashlib,json
import numpy as np

here=Path(__file__).resolve()
d=here.parents[2]/'docs/results/ext1-pair-replay'
old=d.parent/'ext1-visual-error-audit/results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
meta={}
for key in ('zero','support'):
    meta[key]=json.loads((old/f'{key}.json').read_bytes())
    assert meta[key]['split']=='sketchy_1' and sha(old/f'{key}.npz')==meta[key]['sha256']
sketch=meta['zero']['tensors']['sketch']
assert meta['zero']['seen']==0 and sketch==meta['support']['inputs']['sketch']
assert sha(d/'escape.npz')=='aaf4ba6ba971bb46ce578c466170b5b3c694e81829d303b8b09882f94ac948ce'
exit_probe=json.loads((d/'exit-check.json').read_bytes())
assert exit_probe['source']==sha(d/'escape.npz') and exit_probe['probe']==sha(here.with_name('check_exit.py'))
assert exit_probe['count']==14179 and exit_probe['minimum']>1e-30 and exit_probe['delta']<1e-10
print('minimum exit',exit_probe['minimum'],'replay max error',exit_probe['delta'])
for key in ('address','escape'):
    with np.load(d/f'{key}.npz') as probe:
        assert probe['code']==sha(here.with_name(key+'.py')) and probe['sketch']==sketch
        assert probe['err']<1e-6 and np.isfinite(probe['values']).all()
        print(key,'feature max error',probe['err'])
z=np.load(old/'zero.npz');y=z['class_id'];support=np.load(old/'support.npz')['sketch']
a=np.load(d/'address.npz')['values'];v=np.load(d/'escape.npz')['values']
assert v.shape==(14179,13,7) and (v>=0).all() and np.array_equal(np.unique(y),np.arange(25))
m,b,initial,l8,h8,l32,h32=np.moveaxis(v,2,0)
np.testing.assert_allclose(m[:,-1],support[:,1],atol=1e-7,rtol=0)
np.testing.assert_allclose(m[:,-1],m[:,:12].mean(1),atol=1e-12,rtol=0)
np.testing.assert_allclose(a[:,0]/49,support[:,0],atol=1e-7,rtol=0)
assert (m>0).all() and (m<=1+1e-6).all() and (b<=initial+1e-12).all()
assert (initial<=m+1e-12).all() and (h8<=b+1e-12).all() and (h32<=b+1e-12).all()
l=np.maximum(l8,l32);h=np.minimum(h8,h32)
assert (l<=h+1e-12).all() and (l[:,-1]<=h[:,:12].mean(1)+1e-12).all()
l=np.minimum(l,h)
print('queries',len(y),'heads',12,'intersection widths at 8, 32, joint',*(f'{w[:,:12].mean():.9f}' for w in (h8-l8,h32-l32,h-l)))
boot=np.random.default_rng(42).multinomial(25,np.full(25,1/25),5000)
ones=np.ones(len(y));A=z['loss'].sum(1)[:,2].astype(float)
def show(label,low,high,weight=ones,norm=ones):
    def group(x): return np.bincount(y,weights=x*weight)
    den=group(norm);num=np.stack([group(low),group(high)],axis=1)
    point=num.sum(0)/den.sum();sample=boot@num/(boot@den)[:,None]
    ci=np.quantile(sample,[.025,.975],axis=0).diagonal()
    print(f'{label:32s}',*(f'{x:.8f}' for x in np.r_[point,ci]))
print('quantity                         low         high        outer-p025  outer-p975')
mass=m[:,-1];direct=a[:,2]*mass
mean=lambda x:x[:,:12].mean(1)
maxhead=lambda x:x[:,:12].max(1)
show('blank mass',mass,mass)
show('initial mean',mean(initial),mean(initial))
show('mean over heads',mean(l),mean(h))
show('mean over heads / blank mass',mean(l),mean(h),norm=mass)
show('mean over heads / initial',mean(l),mean(h),norm=mean(initial))
show('max over heads',maxhead(l),maxhead(h))
show('mean heads, weighted by A',mean(l),mean(h),weight=A)
show('max heads, weighted by A',maxhead(l),maxhead(h),weight=A)
show('pooled',l[:,-1],h[:,-1])
show('pooled, weighted by A',l[:,-1],h[:,-1],weight=A)
show('pooled direct',direct,direct)
show('pooled minus direct',l[:,-1]-direct,h[:,-1]-direct)
show('pooled / direct',l[:,-1],h[:,-1],norm=direct)
show('pooled conditional',l[:,-1]/mass,h[:,-1]/mass)
show('direct conditional',a[:,2],a[:,2])
show('pooled less than direct',(h[:,-1]+1e-12<direct)*1.,(l[:,-1]-1e-12<direct)*1.)
print('per-query mean-head upper p50 p95 p99 max',*(f'{x:.8f}' for x in np.quantile(mean(h),[.5,.95,.99,1])))
print('mean-head upper larger in A-weighted than raw by class',sum(np.average(mean(h)[y==i],weights=A[y==i])>mean(h)[y==i].mean() for i in range(25)))

