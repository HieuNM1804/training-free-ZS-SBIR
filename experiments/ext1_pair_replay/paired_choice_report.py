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
cp=d/'paired_choice.npz';R=np.load(cp)
assert sha(cp)=='c819bf350d54a17c1269ba55094c361de4fe33b164e2ce45413574c45d061345'
assert R['ref']==sha(f) and R['code']==sha(here.with_name('paired_choice.py')) and R['cache']==r['cache']
assert R['err']<1e-5 and R['x'].shape==(n,3,6)
A=R['x'].astype(float);assert np.allclose(A[:,0,3],np.load(d/'source_choice.npz')['x'][:,0,3])
for tag,t in zip(['all','A to B','B to A','held mean'],[*A.transpose(1,2,0),A[:,1:].mean(1).T]):
    print(tag);P,S,U,pp,ps,shift=t
    for name,v in zip(['P','S','U','pp','ps','shift'],t):show(name,v)
    show('P-S',P-S);show('S-U',S-U);show('pp-shift',pp-shift);show('shift-ps',shift-ps)
