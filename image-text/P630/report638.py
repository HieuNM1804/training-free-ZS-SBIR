from audit import *
rows=[['ext','seed','type','scope','ratio','lo','hi']]
for k in [0,1]:
 z=np.load(A/f'd638{k}.npz');p=np.load(A/f'd636{k}.npz');y=z['y'];assert np.array_equal(z['idx'],p['idx']) and np.array_equal(y,p['y']);v=z['v'][0];old=p['v'][0];assert np.allclose(v[:,:3],old[:,:3]) and np.isfinite(v).all()
 _,j=np.unique(y,return_inverse=True);nc=j.max()+1;b=np.random.default_rng(42).integers(nc,size=(10000,nc));w=v[:,1];den=np.bincount(j,w);N=den[b].sum(1)
 for seed,offset in [(42,3),(2026,13)]:
  for tag,h in [('forced',offset),('reverse',offset+5)]:
   assert (v[:,h:h+3]>=v[:,h+1:h+4]).all()
   for i,s in enumerate(['strict','positive_200','both_200','all_four_200','matched_depth']):
    mass=np.bincount(j,100*w*v[:,h+i]);row=[k+1,seed,tag,s,mass.sum()/den.sum(),*np.percentile(mass[b].sum(1)/N,[2.5,97.5])];rows.append(row);print(k+1,seed,tag,s,np.round(row[4:],3))
table(A/'results638.csv',rows)
