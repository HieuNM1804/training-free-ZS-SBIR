from audit import *
rows=[['ext','seed','scope','criterion','ratio','lo','hi']]
for k in [0,1]:
 z=np.load(A/f'd640v{k}.npz');p=np.load(A/f'd638{k}.npz');x=z['v'][0];u=p['v'][0];y=z['y'];assert np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']) and np.array_equal(x[:,:3],u[:,:3]);print('peak',z['peak'])
 if k:
  delta=abs(z['scores']-np.load(A/'d6401.npz')['scores']);print('rerun drift',delta.mean(),delta.max());assert delta.max()<1e-5
 _,j=np.unique(y,return_inverse=True);nc=j.max()+1;b=np.random.default_rng(42).integers(nc,size=(10000,nc));w=x[:,1]
 for seed,h in [(42,3),(2026,13)]:
  for scope,l,f in [('all',h,h+5),('reverse_200',h+5,h+7)]:
   assert np.array_equal(x[:,l],u[:,f]);den=np.bincount(j,w*x[:,l]);assert (x[:,[l+1,l+3]]==0).all()
   for stat,ix in [('orientation',l+2),('both_correct',l+4)]:
    mass=np.bincount(j,100*w*x[:,ix]);N=den[b].sum(1);r=[k+1,seed,scope,stat,mass.sum()/den.sum(),*np.percentile(mass[b].sum(1)/N,[2.5,97.5])];rows.append(r);print(*r[:4],np.round(r[4:],5))
table(A/'results641.csv',rows)
