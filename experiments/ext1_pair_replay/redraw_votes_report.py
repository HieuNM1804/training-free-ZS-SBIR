from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'redraw_votes-plan.md')=='79d20f7918195c2fa1be33f1b58583a329372c95c2b2b712798091806cdec663'
a=np.load(d/'redraw_peak.npz');b=np.load(d/'ink_vote.npz');c=np.load(d/'word_collision.npz');y=c['y'];j=np.arange(len(y))
assert b['code']==sha(p.with_name('ink_vote.py')) and a['code']==sha(p.with_name('redraw_peak.py'))
x=a['x'];m=(x.argmax(2)[:,[0,-1]]!=y[:,None]).all(1)
n,r=b['x'][:,0,:2].T;votes=np.rint(n*r).astype(int);assert abs(n*r-votes).max()<1e-8
loss=np.load(d/'gram_common.npz')['x'][0].astype(float).sum(1)*100
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);N=np.bincount(y)
def show(name,u):
    z=np.bincount(y,u);ci=np.quantile((w@z)/(w@N),[.025,.975]);print(name,'%.6f [%.6f %.6f]'%(u.mean(),*ci))
assert n.min()>=1 and abs((loss*m).mean()-14.32728)<1e-5
print('ink votes are fixed-prefix head-weighted per site before summation',m.sum())
ctr=np.zeros(len(y))
for name,flag in zip(('none','one','minority','majority'),(votes==0,votes==1,(votes>=2)&(2*votes<=n),(votes>=2)&(2*votes>n))):
    t=m&flag;ctr+=t;print(name,t.sum());show('loss',loss*t)
np.testing.assert_array_equal(ctr,m)
show('none minus half',loss*m*((votes==0)*1.-.5));show('at least two',loss*m*(votes>=2))
