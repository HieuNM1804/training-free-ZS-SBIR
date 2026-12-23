from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'crossover-plan.md')=='23981a03e830e0daacf2832308830c0a56238cc00a0636a66e0cc1eec6ffcdf2'
g=np.load(d/'crossover.npz');a=np.load(d/'single_ray.npz');b=np.load(d/'word_collision.npz');r=np.load(d/'raw_vote.npz');ref=np.load(d.parent/'ext1-visual-error-audit/results/recorded.npz')
assert g['code']==sha(p.with_name('crossover.py')) and g['err']<1e-5 and a['cache']==g['cache']==r['cache'] and g['tokens']==b['tokens'] and g['evaluator']==b['evaluator']
y=b['y'];np.testing.assert_array_equal(y,ref['class_id']);N=np.zeros((25,601),int);np.add.at(N,(b['gl'],b['gt']),1);missing=N[y,b['qt']]==0
U=g['x']*100;M=a['x'][:,147:196]*100;F=a['x'][:,197]*100;V=g['words'];A,E,m,u=r['x'].astype(float).transpose(2,0,1);E=E>0;delta=M-U
assert U.shape==M.shape==(14179,49) and V.max()<601 and V.min()>=0 and E.any(1).all() and np.isfinite(U).all()
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(name,x,h=y>=0):
 t=np.bincount(y[h],x[h],minlength=25);n=np.bincount(y[h],minlength=25);ci=np.quantile((w@t)/(w@n),[.025,.975]);print(name,h.sum(),'%.6f [%.6f %.6f] %d/25'%(t.sum()/n.sum(),*ci,(t>0).sum()))
assert sha(d/'context_flip-plan.md')=='ef51e44ad9899e1b8ea02ffc4c44c37a100e3f657674d24b013ab3779eba758f'
c=np.load(d/'context_flip.npz');z=c['metrics'].astype(float)*100;v=c['x']*100
assert c['code']==sha(p.with_name('context_flip.py')) and c['cache']==g['cache'] and c['evaluator']==g['evaluator'] and c['err']<1e-5
assert v.shape==(14179,50) and z.shape==(14179,6,2) and np.isfinite(v).all() and np.isfinite(z).all()
np.testing.assert_array_equal(z[:,[0,4]],g['metrics'].astype(float)*100)
print(c['gpu'],c['err'],'AP P@100',z.mean(0))
uu,um,mu,mm,iso,ctx=z[:,:,0].T
print('F rounding',abs(mm-F).mean(),abs(mm-F).max(),abs(v[:,0]-F).max())
D=((mm-um)+(mu-uu))/2;N=((mm-mu)+(um-uu))/2
np.testing.assert_allclose(D+N,mm-uu)
assert sha(d/'context_sum-plan.md')=='dd804b34e4fc6a5a52ee48f8a7030bb898043e100a7dd7adb1707a2e62a51e18'
t=np.load(d/'self_pull.npz');assert t['cache']==c['cache'];length=np.sqrt(t['x'].diagonal(axis1=1,axis2=2).astype(float));q=length/length.sum(1,keepdims=True)
local=-delta;full=v[:,1:]-v[:,:1];joint=um-mm;single=full.sum(1);effect=joint-single
for tag,x in [('joint',joint),('sum',single),('nonadditive',effect),('test',-effect+joint/2),('sum ink',(full*E).sum(1)),('sum flat',(full*~E).sum(1)),('weighted solo',(q*local).sum(1)),('weighted ink',(q*local*E).sum(1)),('weighted flat',(q*local*~E).sum(1)),('beneficial',full.clip(min=0).sum(1)),('beneficial joint',ctx-mm),('beneficial nonadditive',ctx-mm-full.clip(min=0).sum(1)),('weighted rate',100*(q*(local*full<0)).sum(1))]:
 show(tag,x)
print('counts',np.sum((single>0)&(joint<0)),np.sum((single<0)&(joint>0)),len(y))