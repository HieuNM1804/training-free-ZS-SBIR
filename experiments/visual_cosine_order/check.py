"""Calculate locked paired effects, in AP points. R is fixed as in P177."""
from report import *
agg=D/'agg.npz'
if not agg.exists():
 meta,z=load()
 bs=Bootstrap(z['class_ids']); a=z['path_data'];assert a.shape==(14179,2,8)
 assert np.isfinite(a).all()
 error=np.max(abs(a[:,:,:3].sum(2)-a[:,:,3]))
 assert error<1e-10 and a[:,0,5].mean()*100<.005
 for dev in [0,1]:
  for p in sorted((D.parent/'P177/segments'/str(dev)).glob('*.json')):
   r=read(p);sl=slice(2*r['start']+dev,2*r['stop']+dev,2)
   with np.load(p.with_suffix('.npz')) as old:
    np.testing.assert_array_equal(a[sl,:,3],old['path_data'][:,:,1])
 np.savez(agg,n=bs.weight,data=bs.total(100*a),max_error=error)
with np.load(agg) as z:
 n=z['n']; data=z['data'];error=z['max_error'].item()
assert n.sum()==14179 and n.shape==(25,) and data.shape==(25,2,8)
bs=Bootstrap(np.repeat(np.arange(25),n.astype(int)))
def section(x):
 a,b,h,k,w,u,v,r=x.T
 assert np.allclose(k,a+b+h,atol=1e-9)
 return {s:bs.ci(t) for s,t in zip(('A','B','H','K','early_B','late_B','abs_B','tie','raw','B-A-H','early-late'),(a,b,h,k,w,b-w,u,v,r/100,b-a-h,2*w-b))}
d={s:section(x) for s,x in zip(('Q','P','P-Q'),(data[:,0],data[:,1],data[:,1]-data[:,0]))}
old=read(D.parent/'P177/decision.json')['P-Q']['K']
x=d['P-Q'];np.testing.assert_allclose(old[:3],[x['K']['mean'],*x['K']['ci95']],atol=1e-7)
d['passed']=[bool(x[k]['ci95'][0]>0) for k in ('B','B-A-H','early-late')]
d['max_error']=error
write('decision.json',d)
print([(k,v['mean'],v['ci95'])for k,v in x.items()],d['passed'])
