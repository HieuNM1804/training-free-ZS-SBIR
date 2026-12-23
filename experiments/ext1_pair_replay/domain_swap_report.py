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
cp=d/'domain_swap.npz';R=np.load(cp)
assert sha(cp)=='87d896c64777f2b382eb238d55961ed0c88f5fcc2168c293bfcda06c8a2e8f85'
assert R['ref']==sha(d/'paired_choice.npz') and R['code']==sha(here.with_name('domain_swap.py')) and R['cache']==r['cache']
assert R['err']<1e-5 and R['x'].shape==(n,2,4,3)
A=R['x'];assert np.array_equal(A[:,:,3],np.load(d/'paired_choice.npz')['x'][:,1:,:3])
assert ((A>=0)&(A<=1+1e-6)).all()
for tag,t in zip(['A to B','B to A','held mean'],[A[:,0],A[:,1],A.mean(1)]):
    print(tag)
    for j in (1,2):
        g=(t[:,:3,0]-t[:,:3,j]).T
        print('direction P minus',('S' if j==1 else 'U'))
        for name,u in zip(['P','S','U'],g):show(name,u)
        show('P-S',g[0]-g[1]);show('P-U',g[0]-g[2])
