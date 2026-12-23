from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'root_rank.npz';r=np.load(f);assert sha(f)=='4002654201a1dd71bcba2ef414023d53851d7990070f3696ad32a00cc2cb2d41'
assert r['code']==sha(here.with_name('root_rank.py')) and r['bl']==sha(here.with_name('ref_bilinear.py'))
a=d/'ref-bilinear-base.npz';assert r['ref']==sha(a) and r['cache']==np.load(d/'route_rank.npz')['cache'][0]
z=np.load(a);y=z['class_id'];I=np.arange(len(y));x=r['x'].astype(float);assert x.shape==(14179,3,2)
err=abs(x[:,0]-z['published_sketch'][:,:2]);assert err.max()==r['err'] and err.max()<1e-6
lo,hi,two,neg,res=r['eig'].T;assert (hi>two).all() and res.max()<1e-4
print('errors',err.max(),res.max(),'negative',sum(lo<0),'gap',min(hi-two))
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v,ids=I):
    l=y[ids];s=np.bincount(l,weights=v);t=100*(W@s)/(W@np.bincount(l));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((s>0).sum()))
full,one,g=x.transpose(1,2,0)
cp=d/'anchor.npz';R=np.load(cp)
assert sha(cp)=='d6b4fff38ca8527830b47b80a0d784d362829ef6e969bd10cb417b94470ea378'
assert R['code']==sha(here.with_name('anchor.py')) and R['ref']==sha(f)
assert R['bl']==r['bl'] and R['cache']==r['cache'] and R['x'].shape==(14179,2,3)
assert np.isfinite(R['x']).all() and (R['aux'][:,0]>0).all()
b,c=R['x'].astype(float).transpose(1,2,0);print('min c',R['aux'][:,0].min())
fp=d/'photo_axis.npz';V=np.load(fp)
assert sha(fp)=='d8895102e960fa8ef4791ad15675c24366cd240ee65efae8090aee2ae34a734c'
assert sha(d/'photo_axis-plan.md')=='95c0395a6b2fa46013e555da9eb7e1a7a559d9c03dab63ee036cbdb88d61d747'
assert V['code']==sha(here.with_name('photo_axis.py')) and V['ref']==sha(cp)
assert V['bl']==r['bl'] and np.array_equal(V['cache'],np.load(d/'route_rank.npz')['cache'])
assert V['x'].shape==(14179,4,2) and V['aux'].shape==(17100,3) and (V['aux'][:,0]>0).all()
assert np.isfinite(V['x']).all() and np.array_equal(y,np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'])
P,B,L,C=V['x'].astype(float).transpose(1,2,0);F=z['published'][:,:2].astype(float).T
err=np.max(abs(P-full));print('max reference error',err,'min c',V['aux'][:,0].min());assert err<1e-6
for name,v in [('P',P),('B',B),('unit B',L),('C',C),('F',F),('F-B',F-B),('F-C',F-C),('F-P',F-P),('unit B minus B',L-B),('P minus unit B',P-L),('2B-F-P',2*B-F-P),('sketch excess',full-b[:2]-F+B)]:
    show(name,v[0]);show('P100',v[1])
