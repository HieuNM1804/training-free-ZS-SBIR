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
print(g['gpu'],g['err'],g['metrics'].astype(float).mean(0)*100)
for k in (0,1):
 x=g['metrics'][:,k,0].astype(float)*100;show('AP',x);show('vs F',x-F);show('vs historical',x-100*ref['ap_p'][:,0].astype(float));show('absent vs F',x-F,missing)
for h in [y>=0,missing]:
 show('ink M-U',((delta*E).sum(1)/E.sum(1)),h)
 for i,j in [(1,0),(0,1),(1,1),(0,0)]:
    t=E&(u==i)&(m==j);z=t&h[:,None];print(i,j,z.sum(),'U M sameWordSketch sameWordPhoto',np.round([U[z].mean(),M[z].mean(),(V[:,:,0]==V[:,:,2])[z].mean(),(V[:,:,1]==V[:,:,3])[z].mean()],6))
    show('weighted',(A*t*delta).sum(1),h);show('weighted loss',(A*t*np.maximum(-delta,0)).sum(1),h)
