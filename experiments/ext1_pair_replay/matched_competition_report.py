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
cp=d/'matched_competition.npz';R=np.load(cp)
assert sha(cp)=='2375c6f23fb2d77f1da1b05c2c4f65452da0c6aba9f50342148e2d9462cf0cc0'
assert R['ref']==sha(d/'competition.npz') and R['code']==sha(here.with_name('matched_competition.py')) and R['cache']==r['cache']
assert R['err']<1e-5 and R['x'].shape==(n,6,3) and (R['sizes']>0).all()
v=R['x'].astype(float).reshape(n,3,2,3);assert (v>=-2e-7).all() and (v[:,:,:,1]<=v[:,:,:,0]+2e-7).all()
w=np.load(d/'competition.npz')['x'].astype(float);u,t=w[:,:,0],w[:,:,1]
reg=(u.max(1)-u[I,t.argmax(1)]+t.max(1)-t[I,u.argmax(1)])*.5
assert np.max(abs(reg-v[:,0,0,0]))<2e-6
for k,tag in enumerate(['transfer regret','fixed decision cost','maximum gain']):
    w=v[:,:,:,k];delta=w[:,:,0]-w[:,:,1]
    for j in range(3):show(tag+' excess '+str(42+j),delta[:,j])
    show(tag+' rivals',w[:,:,0].mean(1));show(tag+' photos',w[:,:,1].mean(1));show(tag+' excess',delta.mean(1))
