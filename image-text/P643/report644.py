from audit import *
rows=[['ext','seed','group','method','target','pct','lo','hi','n_positive']]
for k in [0,1]:
 z=np.load(A/f'd644{k}.npz');p=np.load(A.parent/'P630'/f'd636{k}.npz');y=z['y'];assert np.array_equal(z['idx'],p['idx']) and np.array_equal(y,p['y']);v=z['v'][0];old=p['v'][0];assert np.allclose(v[:,:3],old[:,:3]) and np.isfinite(v).all()
 _,j=np.unique(y,return_inverse=True);nc=j.max()+1;b=np.random.default_rng(42).integers(nc,size=(10000,nc))
 for seed,offset in [(42,3),(2026,45)]:
  assert np.array_equal(v[:,offset],old[:,4 if seed==42 else 7]);w=v[:,1]
  for tag,h in [('reverse',offset),('correct',offset+21)]:
   den=np.bincount(j,w*v[:,h]);N=den[b].sum(1)
   for i,m in enumerate(['clr','image','DD','raw','FP']):
    for t,stat in enumerate(['orientation','both_correct','anchor_correct','other_correct']):
     mass=np.bincount(j,100*w*v[:,h+1+i+5*t]);ci95=np.percentile(mass[b].sum(1)/N,[2.5,97.5]);row=[k+1,seed,tag,m,stat,mass.sum()/den.sum(),*ci95,int((mass>50*den).sum())];rows.append(row)
     if seed==42 and (t<2 or i==1):print(k+1,tag,m,stat,np.round(row[5:],4))
table(A/'results644.csv',rows)
