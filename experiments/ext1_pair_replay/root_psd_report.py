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
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v,ids=I):
    l=y[ids];s=np.bincount(l,weights=v);t=100*(W@s)/(W@np.bincount(l));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((s>0).sum()))
full,one,g=x.transpose(1,2,0)
cp=d/'root_psd.npz';R=np.load(cp)
assert sha(cp)=='ce127635f1f0f26d82c6e1b630c10c9c42f794441dc181eb9674491d3f091c64'
assert R['code']==sha(here.with_name('root_psd.py')) and R['ref']==sha(f)
assert R['bl']==r['bl'] and R['cache']==r['cache'] and R['x'].shape==(14179,4)
assert np.max(abs(R['eig']-r['eig']))<1e-9
ap,prec,pgap,fgap=R['x'].astype(float).T
show('PSD',ap);show('P100',prec);show('A-P',full[0]-ap);show('P-top',ap-one[0]);show('2P-A-top',2*ap-full[0]-one[0]);show('P-global',ap-g[0])
show('100*margin A-P',fgap-pgap);show('P-zero',ap-np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['ap_p'][:,0]);print('P reaches point gate',bool(100*ap.mean()>=71.39))
