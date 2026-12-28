from audit import *
for f,h in json.loads((A/'mass-locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','group','order','n','inf','ties','strict','needed_med','mix_pct','pair_med','peak_med','above_pair','above_peak','strict_lo','strict_hi']]
for k in (0,1):
 a=np.load(A/f'pair{k}.npz');z=np.load(A/f'mass{k}.npz');r=np.load(A.parent/f'P458/rank{k}.npz');assert all(np.array_equal(z[f],a[f])for f in ('sel','rival','qsha','psha','gallery'))
 x=a['x'];m=z['x'];i=a['sel'];y=r['y'][i];rank=r['res'][i,y,0];win=x[:,10]>x[:,11];pair=x[:,10]+x[:,11];peak=x[:,12];eps=1e-12
 assert np.max(abs(m[:,4:6]-x[:,2:4]))<eps and (m[:,3]<-eps).all() and np.max(abs(m[:,3]+x[:,1]))<eps
 assert np.allclose(np.maximum(-m[:,2],0),x[:,6],atol=eps,rtol=0) and (m[:,1]<=m[:,0]+eps).all()
 for g,v in [('outside',win&(rank>32)),('deep',win&(rank>512)),('inside',win&(rank<=32)),('loses',~win),('all',rank>0)]:
  for j,key in enumerate(['boost','transfer_first']):
   t=m[v,j];d=m[v,2];peak0=peak[v];pair0=pair[v];ci0=ci(100.*(d>eps),y[v]);mix=100*(1-1/(1+t));row=[k+1,g,key,len(t),np.isinf(t).sum(),(abs(d)<=eps).sum(),(d>eps).sum(),np.median(t),np.median(mix),np.median(t/pair0),np.median(t/peak0),(t>pair0).sum(),(t>peak0).sum(),*ci0[1:3]];rows.append(row)
   if g in ['outside','deep'] or not j:print(*row[:7],np.round(row[7:],6))
table(A/'thresholds.csv',rows)
