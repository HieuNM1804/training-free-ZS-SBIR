from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'flatshift.npz';r=np.load(f);assert sha(f)=='9037c0ad457691f51f53454ad7e15d2239909b977e93c64cf882c57b14e4569c'
assert r['code']==sha(here.with_name('flatshift.py')) and r['ref']==sha(d/'vote.npz')
z=np.load(d/'span.npz');x=r['tot'];i=z['indices'][:,0];y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'][i];n=np.bincount(y);assert x.shape==(25,5,19) and (abs(x)<=n[:,None,None]+1e-9).all()
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=W@v/(W@n);print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((v>0).sum()))
assert r['cache']==z['cache']
assert r['hist'].sum()==14179 and n.sum()==14178
print('flat counts from 0 to 49',r['hist'])
def compare(v):
    show('self',v[:,0]);show('orbit',v[:,-1])
    for j,name in enumerate(['other_class','same_class','redraw','orbit'],1):show('self-'+name,v[:,0]-v[:,j])
print('conditional transfer');compare(x[:,:,0]);z=x[:,:,1:].reshape(25,5,2,9)
for j,obs in enumerate([z[:,:,0],z[:,:,1],z.mean(2)]):
    print(['A','B','AB'][j],'actual minus mean of eight label permutations')
    compare(obs[:,:,0]-obs[:,:,1:].mean(2))
