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
show('base',base);show('oracle',a.max(1));show('delta',a.max(1)-base)
for tag,g in [('flat',F),('nonflat',~F)]:
    best=np.maximum(base,(a[:,1:]*g).max(1));show(tag,best);show(tag+' gain',best-base)
show('worst delta',a.min(1)-base);show('random delta',a[:,1:].mean(1)-base)
show('largest angle delta',a[I,h.argmax(1)]-base);show('share AP improved',(a[:,1:]>base[:,None]).mean(1))
for j,(v,w) in enumerate([(b,c),(c,b)]):
    print('select on',j);idx=v.argmax(1);show('held oracle',w.max(1)-w[:,0]);show('transfer',w[I,idx]-w[:,0]);show('over redraw',w[i,idx[i]]-w[i,idx[peer]],i)
