from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'route_race.npz';r=np.load(f);assert sha(f)=='314d06c1781f255d17fff178ea4ec011a8d486d1bd2b9768ff270f39c79b6459'
assert r['code']==sha(here.with_name('route_race.py')) and r['ref']==sha(d/'route_rank.npz')
assert np.array_equal(r['cache'],np.load(d/'route_rank.npz')['cache']) and r['err']<1e-5
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];n=len(y)
x=r['x'].astype(float);I=np.arange(n);assert x.shape==(4,14179,9)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v,ids=I):
    l=y[ids];s=np.bincount(l,weights=v);t=100*(W@s)/(W@np.bincount(l));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((s>0).sum()))
a,b,c,e,k,l,peer_rr,peer_top,peer_n=x.transpose(2,0,1)
def top(m,n):return (m+n<10).astype(float)
A=top(a,b);assert np.array_equal(A,np.load(d/'route_rank.npz')['x'][1:,:,2])
for name,v in [('all top',A),('count inside',a/100),('count outside',b/100),('midrank inside',c/k),('midrank outside',e/l),('global RR',1/(a+b+1)),('within RR',1/(a+1)),('top within',top(a,0)),('excess RR',1/(a+1)-peer_rr),('excess top',top(a,0)-peer_top),('excess count',(a-peer_n)/100)]:
    print(name, np.round(v.mean(1)*100,5));show('aa-mm',v[3]-v[0]);show('interaction',v[3]-v[1]-v[2]+v[0])
t=.5*(A[-1]-top(a[0],b[-1])+top(a[-1],b[0])-A[0]);show('within top contribution',t);show('across top contribution',A[-1]-A[0]-t)
