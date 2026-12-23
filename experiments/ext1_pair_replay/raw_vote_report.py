from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'raw_vote-plan.md')=='5d4b95a10e9f15cd9d8aac67f8a3e33ae4df4f72ddf9a44b27da0ec582c617b2'
a=np.load(d/'redraw_peak.npz');b=np.load(d/'write_pair.npz');y=np.load(d/'word_collision.npz')['y'];r=np.load(d/'raw_vote.npz')
assert r['code']==sha(p.with_name('raw_vote.py')) and r['cache']==b['cache'] and r['err']<2e-6
att,e,v,u=r['x'].astype(float).transpose(2,0,1);ink=e>0;v=v>0;u=u>0
n=(ink&v).sum(1);np.testing.assert_array_equal(n,b['x'][:,0]);m=(a['x'].argmax(2)[:,[0,-1]]!=y[:,None]).all(1)&(n>=2)
ok=(n>0)&(n<ink.sum(1))&(u&ink).any(1)&(~u&ink).any(1)
def auc(k,yes):
    i,j=np.nonzero(ink[k]&yes[k])[0],np.nonzero(ink[k]&~yes[k])[0]
    rel=att[k,i,None]-att[k,j];dist=abs(e[k,i,None]-e[k,j]);s=(rel>0)+.5*(rel==0)
    def near(t):return .5*sum(np.average(t,axis=h,weights=dist==dist.min(h,keepdims=True)).mean() for h in (0,1))
    return [s.mean(),near(s),dist.mean(),near(dist),s.size]
rows=np.zeros((len(y),2,5))
for k in np.where(ok)[0]:rows[k]=[auc(k,f) for f in (v,u)]
np.testing.assert_allclose(rows[ok,0,0],b['x'][ok,4],atol=1e-6)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);passed=True
for group in (ok&m,ok):
    N=np.bincount(y[group],minlength=25);print('queries',group.sum(),'classes',(N>0).sum())
    for lab,z in zip(('weighted','raw'),rows[group].transpose(1,0,2)):
        print(lab,'pairs',int(z[:,4].sum()),'edge gap %.7f matched %.7f'%tuple(z[:,2:4].mean(0)))
        for a1 in z[:,:2].T:
            val=np.bincount(y[group],a1,minlength=25);ci=np.quantile((w@val)/(w@N),[.025,.975]);print('%.6f [%.6f %.6f]'%(a1.mean(),*ci));passed &= ci[0]>.5
print('pass',passed)
