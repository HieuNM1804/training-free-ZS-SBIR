from audit import *
rows=[['ext','cut','seed','type','AP','queries_with_hits','loss_covered_pct','ratio','lo','hi']]
for k in [0,1]:
 z=np.load(A/f'd636{k}.npz');old=np.load(A/f'd630{k}.npz');y=z['y'];v=z['v'];assert np.array_equal(z['idx'],old['idx']) and np.array_equal(y,old['y']);err=abs(v[0,:,0]-old['scores'][:,0,0]);print('AP error',err.max());assert err.max()<1e-5 and np.isfinite(v).all()
 _,j=np.unique(y,return_inverse=True);nc=j.max()+1;b=np.random.default_rng(42).integers(nc,size=(10000,nc))
 for h,x in enumerate(v):
  ap,w,valid=x[:,:3].T;assert (w+ap<1.00001).all();den=np.bincount(j,w);c=200 if not h and k else 'all'
  for seed,offset in [(42,3),(2026,6)]:
   for t,tag in enumerate(['forced_any','reverse_any','forced_fraction']):
    mass=np.bincount(j,100*w*x[:,offset+t]);s=mass[b].sum(1)/den[b].sum(1);row=[k+1,c,seed,tag,100*ap.mean(),int(valid.sum()),100*w.sum()/(1-ap).sum(),mass.sum()/den.sum(),*np.percentile(s,[2.5,97.5])];print(*row[:4],np.round(row[4:],4));rows.append(row)
table(A/'results636.csv',rows)
