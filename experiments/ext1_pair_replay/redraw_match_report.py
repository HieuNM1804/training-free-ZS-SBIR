from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'redraw_match-plan.md')=='419b363f4e88d5fe5bf33709adad4d094a12168e8a27cdee79d063849662576b'
a=np.load(d/'redraw_match.npz');b=np.load(d/'redraw_sort.npz');c=np.load(d/'word_collision.npz');i,j=b['ix'].T
assert a['code']==sha(p.with_name('redraw_match.py')) and a['ref']==sha(d/'redraw_sort.npz')
for key in ('cache','evaluator'):assert a[key]==b[key]
assert np.all(a['cost'][:,1]<=a['cost'][:,0]+1e-7)
print('cost ratio',a['cost'][:,1].sum()/a['cost'][:,0].sum(),a['gpu'])
x=b['ap'][:,:,0].astype(float)*100;z=a['ap'].astype(float)*100;assert z.shape==(len(i),2,2,4)
low=x[:,[0,1,4,5]];high=x[:,[2,3,6,7]];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
s=c['src'][i];y=c['y'][i];t=np.array([2,1,1,2])/6
for mask in [i!=j,b['blank'][i]==b['blank'][j]]:
    _,v=np.unique(s[mask],return_inverse=True);h=1/np.bincount(v)[v];g=y[mask];n=np.bincount(g,h,minlength=25);print('pairs',mask.sum(),'sources',len(np.unique(v)))
    def show(name,r):
        a=np.bincount(g,h*r[mask],minlength=25);den=w@n;ci=np.quantile((w@a)/den,[.025,.975]);print(name,'%.5f [%.5f %.5f] %d'%(a.sum()/n.sum(),*ci,(a>0).sum()))
    for k,label in enumerate(('I','H')):
        K,V=z[:,k,0],z[:,k,1];dv=((V-low)+(high-K))*.5@t;dk=((K-low)+(high-V))*.5@t
        np.testing.assert_allclose(dv+dk,(high-low)@t,atol=1e-9)
        for name,val in zip(('V','K','V-K','V on 00','K on 00'),(dv,dk,dv-dk,V[:,0]-low[:,0],K[:,0]-low[:,0])):show(label+' '+name,val)
