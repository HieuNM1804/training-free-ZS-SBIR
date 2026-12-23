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
cp=d/'gap_site.npz';R=np.load(cp)
assert sha(cp)=='8f8833176b097a413682f5640ac284680836cb043ad48c3fb350a14cf46407a9'
assert R['ref']==sha(d/'paired_choice.npz') and R['code']==sha(here.with_name('gap_site.py')) and R['cache']==r['cache']
assert R['err']<1e-5 and R['x'].shape==(n,3,8)
A=R['x'].astype(float);assert np.allclose(A[:,:,6:],np.load(d/'paired_choice.npz')['x'][:,:,:2])
for tag,t in zip(['all','A to B','B to A','held mean'],[*A.transpose(1,2,0),A[:,1:].mean(1).T]):
    print(tag);P=t[::2];S=t[1::2];g=P-S
    for k,v in zip(['00','10','01','11'],g):show(k,v)
    for key,m in [('P',P),('S',S),('gap',g)]:
        a,b,c,e=m;show(key+' K',b-a);show(key+' V',c-a);show(key+' interaction',e-b-c+a);show(key+' total',e-a)
    show('majority',g[3]-2*g[0])
