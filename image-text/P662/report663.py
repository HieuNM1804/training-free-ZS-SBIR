from audit import *
rows=[['split','set','extra','oracle','gain','lo','hi','wins','misses','rescued','miss_part','bothlow_part','bothhit_part']]
for k in (0,1):
 z=np.load(A/f'b662{k}.npz');old=np.load(A.parent/'P643'/f'd651{k}.npz');y=z['y'];x=z['v'][:,0,:].astype('f8')*100;all7=100*old['v'][:,:,0]
 assert all(np.array_equal(z[t],old[t]) for t in ['idx','y']) and np.isfinite(x).all()
 assert np.max(abs(x[:,:2]-all7[:,[0,5]]))<.002
 counts=np.rint(z['v'][:,1,:]*200);assert np.array_equal(counts[:,:2],old['v'][:,[0,5],1]);miss=counts[:,:2].max(1)==0;hit=counts[:,:2].min(1)>0
 two=x[:,:2].max(1);low=two<20
 for label,best in [('DD_FP',two),('P651',all7.max(1))]:
  for j,name in [(2,'response'),(4,'fixed_context')]:
   d=np.maximum(x[:,j]-best,0);assert (d>=0).all() and np.allclose(best+d,np.maximum(best,x[:,j]));r=[k+1,label,name,best.mean(),*ci(d,y)[:4],int(miss.sum()),int((miss&(counts[:,j]>0)).sum()),(d*miss).mean(),(d*low).mean(),(d*hit).mean()];rows.append(r);print(*r[:3],np.round(r[3:],6))
table(A/'results663.csv',rows)
