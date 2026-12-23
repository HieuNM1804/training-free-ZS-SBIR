from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'omit.npz';r=np.load(f);assert sha(f)=='a0ca14c26a1ea302d76f4442bc941936eee249581a257ff7af40770fbbc02746'
assert r['code']==sha(here.with_name('omit.py')) and r['ref']==sha(d/'halves.npz')
ids=np.load(d/'span.npz');assert ids['cache']==r['cache'];i,_,_,peer=ids['indices'].T
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];n=len(y)
x=r['x'].astype(float);a,b,c,h=x.transpose(2,0,1);F=r['flat'];I=np.arange(n)
assert r['err']<1e-5 and x.shape==(14179,50,4) and (x>=0).all()
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v,ids=I):
    l=y[ids];s=np.bincount(l,weights=v);t=100*(W@s)/(W@np.bincount(l));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((s>0).sum()))
base=a[:,0];err=abs(base-z['ap_p'][:,0]);print('AP error',round(err.mean(),9),round(err.max(),8));assert err.mean()<1e-6
cp=d/'competition.npz';R=np.load(cp)
assert sha(cp)=='a4b6db8632ccbafc40d5e1851f402903ccaaea8f56969c3070d9654f96b22e50'
assert R['ref']==sha(f) and R['code']==sha(here.with_name('competition.py')) and R['cache']==r['cache']
assert R['err']<1e-5 and R['x'].shape==(n,50,4) and np.all(R['split'].sum(1)==12) and not R['split'].diagonal().any()
for title,j in zip(['positive','contrast','sketch contrast'],R['idx'].T):
    show(title,a[I,j]);show(title+' gain',a[I,j]-base)
z=R['x'].astype(float);gaps=[]
for k,name in enumerate(['rivals','photos']):
    l=[]
    for side in [0,1]:
        v,w=z[:,:,2*k+side],z[:,:,2*k+1-side];t=w[I,v.argmax(1)];l.append(w.max(1)-t)
        show(name+' transfer',t-w[:,0]);show(name+' gap',l[-1]);show(name+' max',w.max(1)-w[:,0])
    gaps.append(np.mean(l,0))
show('extra regret under rival change',gaps[0]-gaps[1])
