"""Attribution of the failed intervention from unchanged permutations."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:sha256(f.read_bytes()).hexdigest()
assert sha(d/'weight_cross-plan.md')=='ecb1e37b236d3add78b4bfa0b2b2aabecae3f20254e6acbe77eaeb6502f8b000'
r=np.load(d/'weight_cross_replay.npz');m=np.load(d/'weight_null.npz');u=np.load(d/'radial_axis.npz');a=r['ap'];x=r['x'];y=r['y'];g=r['g']
assert sha(p.with_name('weight_cross_replay.py'))==r['code'] and m['code']==r['wn'] and m['axis']==u['code']
for k in ['base','photo','sketch','y']:np.testing.assert_array_equal(r[k],m[k]);np.testing.assert_array_equal(r[k],u[k])
np.testing.assert_array_equal(g,u['g']);np.testing.assert_allclose(a[:,:2],m['a'][:2,:,0].T,atol=4e-7,rtol=0)
assert x.shape==(25,17100,3) and x.min()>=0 and not x[g,np.arange(len(g))].any() and np.all(a[:,2]>=a[:,:2].max(1)-1e-12)
for z,t in [(x[:,:,0],1-a[:,0]),(x[:,:,1]-x[:,:,2],a[:,1]-a[:,0])]:np.testing.assert_allclose(z.sum(1),np.bincount(y,t),atol=1.e-8)
print(r['gpu'],r['code'],sha(d/'weight_cross_replay.npz'));print('AP',a.mean(0)*100,'max error',np.max(abs(a[:,:2]-m['a'][:2,:,0].T)))
np.testing.assert_array_equal(r['check'],m['a'][:2,:,0].T)
first=np.load(d/'weight_cross.npz');assert first['code']==sha(p.with_name('weight_cross.py'))
print('first errors',np.sum(abs(first['ap'][:,:2]-r['check'])>4e-7,axis=0),'mAP difference',100*np.mean(first['ap'][:,:2]-r['check'],axis=0))
w=np.zeros(len(g))
for j in range(25):
 z=u['x'][g==j,25];v=np.median(z);h=(z>v).astype(float)
 if np.any(z==v):h[z==v]=(len(h)/2-h.sum())/sum(z==v)
 assert abs(h.sum()-len(h)*.5)<1e-6;w[g==j]=h
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);den=B@np.bincount(y)
def stat(tag,t):print(tag,'%.6f [%.6f,%.6f] %d/25'%(100*t.sum()/len(y),*np.quantile(100*(B@t)/den,[.025,.975]),(t>0).sum()))
for key,v in [('all',np.ones(len(g))),('high',w),('low',1-w),('diff',2*w-1)]:
 l,b,c=(x*v[None,:,None]).sum(1).T
 for tag,t in zip(['loss','benefit','harm','net'],[l,b,c,b-c]):stat(key+' '+tag,t)
stat('ceiling gain',np.bincount(y,a[:,2]-a[:,0]))

# Independent exhaustive check on all two-positive, two-negative rankings.
import ast,itertools
source=p.with_name('weight_cross.py');body=ast.parse(source.read_text(encoding='utf8')).body
only=next(q for q in body if isinstance(q,ast.FunctionDef) and q.name=='audit')
ns={'np':np};exec(compile(ast.Module(body=[only],type_ignores=[]),str(source),'exec'),ns)
perms=list(itertools.permutations(range(4)))
def direct(o):
    prec=[sum(t<2 for t in o[:j+1])/(j+1) for j,k in enumerate(o) if k<2]
    return np.mean(prec),tuple(sum(v<2 for v in o[:o.index(k)]) for k in [2,3])
ref=list(map(direct,perms));tested=0
for k,left in enumerate(perms):
 for h,right in enumerate(perms):
    labels=np.array([0,0,1,1]);x0=np.zeros((1,4,3));a0=np.zeros((1,3))
    ns['audit'](0,np.array(left),np.array(right),labels,[0],x0,a0)
    oracle=max(ap for ap,pos in ref if all(pos[j] in (ref[k][1][j],ref[h][1][j]) for j in [0,1]))
    np.testing.assert_allclose(a0[0],[ref[k][0],ref[h][0],oracle],rtol=0,atol=1e-12);tested+=1
print('exhaustive ranking pairs OK',tested)
