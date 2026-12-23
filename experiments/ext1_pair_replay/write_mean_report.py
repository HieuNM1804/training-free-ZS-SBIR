from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'write_mean-plan.md')=='bba8d7a94bdcb48d63547c54b5dc8f95bc6039cdc51b66bc7046b89468d7a1be'
r=np.load(d/'write_mean.npz');x=r['x'];b=np.load(d/'blank_path.npz')
assert r['code']==sha(here.with_name('write_mean.py')) and r['cache']==b['cache']
assert x.shape==(4,6,2,14179) and np.isfinite(x).all() and x.min()>-1e-12
assert r['err']<1e-5 and r['orth']<1e-6 and r['conv']<.01
assert (x[:,3:]<=x[:,0:1]+1e-10).all() and (x[:,4]<=x[:,3]+1e-10).all()
np.testing.assert_allclose(x[0,:3],x[1,:3]+x[2,:3],atol=1e-10)
# Attention here uses PyTorch MHA. blank_path evaluates the same attention with explicit QKV.
ref=b['x'][1,:,1];diff=np.abs(x[0,1,0]-ref)
print('reference abs rel mean-abs count at old tolerance',diff.max(),(diff/ref).max(),diff.mean(),int((diff>1e-8+1e-7*ref).sum()))
np.testing.assert_allclose(x[0,1,0],ref,rtol=1e-5,atol=1e-8)
assert diff.mean()<1e-9 and np.max(np.abs(x[1,4:]))<1e-12
print(sha(d/'write_mean.npz'),r['gpu'],r['err'],r['conv'],r['orth'])
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for i,name in enumerate(['U','S']):
 for k,v in zip(['total','between','within','Euclidean'],x[:,:,i]):
    agg=np.stack([np.bincount(y,weights=a) for a in v])
    r=agg@w.T;r=r/r[0];mean=v.sum(1)/v[0].sum()
    def report(j,b=0,scale=0):
        t=r[j]-scale*r[b];ci=np.quantile(t,[.025,.975]);return '%.6f [%.6f, %.6f]'%(mean[j]-scale*mean[b],*ci)
    print(name,k,*(f'{m} {report(j)}' for j,m in enumerate(['flat','est','sum2','full25','null25'],1)))
    print('est-flat',report(2,1,1),'full-null',report(4,5,1))
