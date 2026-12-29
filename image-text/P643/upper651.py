from audit import *
rows=[['ext','arms','diagnostic','mAP','delta','lo','hi','wins','miss_part','n1_49_part','n50_149_part','n150plus_part','fraction_on_hit']]
for k in [0,1]:
 z=np.load(A/f'd651{k}.npz');v=z['v'];y=z['y'];assert (np.unique(y,return_counts=True)[1]==40).all();x=v[:,:,0]*100;h=v[:,0,1];groups=np.digitize(h,[1,50,150]);assert np.array_equal(z['pairs'],[[0,0],[1,0],[3,0],[0,1],[1,1],[0,3],[3,3]])
 for label,cols in [('native_q',[0,1]),('native_both',[0,1,3,4]),('q_only',[0,1,2]),('p_only',[0,3,5]),('all7',np.arange(7))]:
  a=x[:,cols];sums=np.stack([a[y==c].sum(0)for c in np.unique(y)]);ix=np.unique(y,return_inverse=True)[1];assert (sums[ix]>=a-1e-8).all()
  for n,b in [('global',a[:,a.mean(0).argmax()]),('class_oracle',a[np.arange(len(y)),sums[ix].argmax(1)]),('leave_one',a[np.arange(len(y)),(sums[ix]-a).argmax(1)]),('query_oracle',a.max(1))]:
   d=b-x[:,0];parts=np.bincount(groups,weights=d,minlength=4)/len(y);assert abs(d.mean()-parts.sum())<1e-8
   r=[k+1,label,n,b.mean(),*ci(d,y)[:4],*parts,parts[1:].sum()/d.mean() if abs(d.mean())>1e-8 else None];rows.append(r)
   if label=='all7' or n=='query_oracle':print(k+1,label,n,np.round(r[3:12],4))
table(A/'upper651.csv',rows)
