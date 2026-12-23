from pathlib import Path
import numpy as np,hashlib,itertools
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'pair_cone-plan.md')=='fa0e0b7becd2d0d181b254adbee87b06866f7e87f7ac0d7bfe960b069c47b023'
a=np.load(d/'pair_cone.npz');b=np.load(d/'ordered_cone.npz');c=np.load(d/'word_collision.npz');y=c['y'];g=c['gl']
assert a['code']==sha(p.with_name('pair_cone.py')) and a['cache']==b['cache'] and a['err']<2e-6
np.testing.assert_array_equal(y,a['y']);x=a['x'];cnt=a['num'];P=np.bincount(g)[y];L=np.load(d/'gram_common.npz')['x'][0].astype(float).sum(1)
assert np.isfinite(x).all() and (cnt>=0).all() and (cnt<=(P*(len(g)-P))[:,None]).all() and np.all((0<=x)&(x<=1))
for h,k in [(0,1),(0,2),(1,3)]:assert (x[:,h]<=x[:,k]+1e-12).all() and (cnt[:,h]<=cnt[:,k]).all()
assert (L>=x[:,2]-1e-6).all();print(a['gpu'],a['err'],'F slack min',round(float((L-x[:,2]).min()),7))
# All orders of six distinct photos and all 3x3 mandatory wrong-before-right relations.
orders=np.array(list(itertools.permutations(range(6)))).argsort(1);r=np.arange(1,4);before=orders[:,3:,None]<orders[:,None,:3];nb=before.sum(1);cost=(1-r/(np.sort(nb,axis=1)+r)).mean(1)
for graph in itertools.product([0,1],repeat=9):
    m=np.reshape(graph,(3,3));valid=(before>=m).all((1,2));z=np.sort(m.sum(0));assert valid.any() and (z/(r+z)).mean()<=cost[valid].min()+1e-12
print('512 graphs x 720 orders OK')
hard=(np.load(d/'redraw_peak.npz')['x'].argmax(2)[:,[0,-1]]!=y[:,None]).all(1)&(b['x'][:,0]>=2);assert hard.sum()==1345
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for mask in (P>0,hard):
    N=np.bincount(y[mask],minlength=25);print('n',mask.sum(),'pairs',int((P*(len(g)-P))[mask].sum()),cnt[mask].sum(0).astype(int))
    for name,z in zip(['all','ink','ord all','ord ink','diff all','diff ink','F'],[*x.T,x[:,2]-x[:,0],x[:,3]-x[:,1],L]):
        t=np.bincount(y[mask],100*z[mask],minlength=25);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(name,'%.6f [%.6f %.6f]'%(t.sum()/N.sum(),*ci))
