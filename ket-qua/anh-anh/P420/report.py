from audit import *
rows=[['split','set','n','rank','DD','best','delta','lo','hi','prob_best_below_DD']]
for k in (0,1):
 q,l,z=[np.load(A.parent/f'P{p}/{k}.npz')for p in (301,302,376)];r=z['ranks'];y=z['y'];h=q['h'];low=(r>32).all(1);assert np.array_equal(y,q['y']) and np.array_equal(y,l['y'])
 a=l['ap'][:,h,y[:,None]].astype(float).mean(0)*100;dd=l['x'][:,:,0].astype(float).mean(0)*100
 assert np.allclose(a[:,0],l['x'][:,:,1].astype(float).mean(0)*100,atol=1e-4)
 for name,m in [('low',low),('all',y>=0)]:
  _,j=np.unique(y[m],return_inverse=True);c=np.bincount(j);n=len(c);b=np.random.default_rng(42).integers(n,size=(10000,n));counts=np.eye(n)[b].sum(1)
  v=np.stack([np.bincount(j,weights=x) for x in (a[m]-dd[m,None]).T],axis=1)
  boot=(counts@v).max(1)/(counts@c);v0=a[m].mean(0);d=dd[m].mean();row=[k+1,name,m.sum(),v0.argmax()+1,d,v0.max(),v0.max()-d,*np.percentile(boot,[2.5,97.5]),(boot<0).mean()];rows.append(row);print(*row)
table(A/'bounds.csv',rows)
