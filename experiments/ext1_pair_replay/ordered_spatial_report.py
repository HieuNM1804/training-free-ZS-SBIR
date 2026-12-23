"""Paired class-bootstrap tests for the single prespecified spatial projection."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'ordered_spatial-plan.md')=='9e6f55bbd91ccda9cbf90bfca70215b30e8c6ba334fe4495b1cb1b5e3d0e5494'
f=np.load(d/'ordered_spatial.npz');r=np.load(d/'native_support.npz')
for t,k in [('m','ordered_route'),('code','ordered_spatial'),('rm','refine_measure'),('nt','native_ties')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['ev']==r['ev']
assert f['base']==sha(d/'refine_audit.npz')
assert f['fixed']=='caa7f762f987036e8841fcb4ee332661bf3bc4f84018f68a6bb4524c9afb6b3c'
assert f['mx'].max()<1e-6 and f['err'][:6].max()<1e-10 and f['err'][6:].max()<1e-5
g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
assert len(g)==17100 and len(y)==14179 and len(n)==25
u=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
np.testing.assert_array_equal(u['class_id'],y)
def sums(V):return np.stack([np.bincount(y,v) for v in V.T],1)
old=np.load(d/'refine_measure.npz')['x']
np.testing.assert_array_equal(old,np.load(d/'refine_audit.npz')['candidate'][:,:4])
np.testing.assert_allclose(sums(old)/n[:,None],f['NN']/n[:,None],rtol=0,atol=1e-6)
print(f['gpu'],f['code'],f['m'],sha(d/'ordered_spatial.npz'))
print('features',f['features'],'queries',f['queries'])
print('KKT, CLS, full attention, single v batch, API',f['err'],'replay',f['mx'])
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
den=B@n
def stat(tag,v):
    val=100*v.sum()/n.sum()
    lo,hi=np.quantile(100*(B@v)/den,[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(tag,val,lo,hi,(v>0).sum()))
    return val,lo,hi
names=['NN','PP','PN','NP','FF','UU']
for a in names:
    V=f[a]
    assert V.shape==(25,4) and np.isfinite(V).all()
    assert (V[:,2]<=V[:,0]+1.e-6*n).all() and (V[:,0]<=V[:,3]+1.e-6*n).all()
    print(a,'AP P@100 low high',np.round(100*V.sum(0)/len(y),7))
    if a!='NN':stat(a+' vs NN',V[:,0]-f['NN'][:,0])
for k,m in [('q',n),('g',np.bincount(g))]:
    v=f[k+'diag']
    assert v.shape==(25,6) and np.isfinite(v).all()
    assert v.min()>=-1.e-7 and (v[:,3]<=m+1e-9).all()
    print(k,'TV P,F,U retained energy, patch mass, 1-cos',np.round(v.sum(0)/m.sum(),7))
v=f['PP'][:,0];a=f['NN'][:,0];q=f['PN'][:,0];h=f['NP'][:,0]
sketch=.5*(q-a+v-h);photo=.5*(h-a+v-q)
np.testing.assert_allclose(sketch+photo,v-a,rtol=0,atol=1.e-9)
stat('sketch marginal',sketch);stat('photo marginal',photo)
stat('photo minus sketch',photo-sketch);stat('interaction',v-q-h+a)
stat('P@100 PP minus NN',f['PP'][:,1]-f['NN'][:,1])
stat('lower tie PP minus upper tie NN',f['PP'][:,2]-f['NN'][:,3])
passed=[100*v.sum()/n.sum()>=75]
for tag,r0,margin in [('B1',sums(r['B'])[:,0],4),('product',sums(u['product'])[:,0],1.5)]+[(j,f[j][:,0],0) for j in ['NN','FF','UU','PN','NP']]:
    z,lo,hi=stat('PP minus '+tag,v-r0)
    passed.append(z>=margin and (tag in ['PN','NP'] or lo>0))
print('pass',all(passed),'criteria',list(map(bool,passed)))
print('class N PP PN NP FF UU paired P-N')
for i,name in enumerate(np.load(d/'radial_loss.npz')['names']):
    print(name,*np.round(100*np.array([*[f[j][i,0] for j in names],v[i]-a[i]])/n[i],5))

