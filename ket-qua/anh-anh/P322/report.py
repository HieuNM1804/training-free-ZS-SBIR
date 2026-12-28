from audit import *
rows=[['split','lo','hi','n','hit','null','delta','L','H','optimistic','chance','surplus','lb','ub','leave_min','leave_max']]
for k in (0,1):
 z=np.load(A.parent/f'P301/{k}.npz');y=z['y'];w=z['w'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];a=np.load(A.parent/f'P294/{k}.npz');b=np.load(A.parent/f'P316/{k}mass316.npz');x=np.load(A.parent/f'P321/{k}.npz')['x'][:,0];gain=(100*(a['x'][:,list(a['r']).index(32)].astype(float)-b['x'][0,:,5])).clip(0);assert np.array_equal(y,b['y']);found=(x[:,:,None]==w).any(1)
 for low,high in [(32,128),(128,512),(512,2048),(2048,8192),(8192,32875),(512,32875),(32,32875)]:
  mask=(r>low)&(r<=high);lab=y[mask];n=len(lab);s=found[mask];hit=s[np.arange(n),lab];G=gain[mask];c=len(w);num=np.zeros((c,c));np.add.at(num,lab,s);cnt=np.bincount(lab,minlength=c)
  def null(j):
   ids=(np.arange(c)!=j);return (num[ids].sum(0)-num.diagonal()*ids)[lab]/(cnt[ids].sum()-cnt[lab]*ids[lab])
  p=null(-1);loo=[((hit-null(j))*G)[lab!=j].mean() for j in np.unique(lab)];row=[k+1,low,high,n,100*hit.mean(),100*p.mean(),*ci(100*(hit-p),lab)[:3],(G*hit).mean(),(G*p).mean(),*ci(G*(hit-p),lab)[:3],min(loo),max(loo)];rows.append(row);print(k+1,low,high,np.round(row[3:],3))
table(A/'specificity.csv',rows)
