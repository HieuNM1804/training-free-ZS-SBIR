from audit import *
rows=[['split','eligible','with_sibling','sources','pairs','common','metric','hard','other','delta','L','H','srcL','srcH']]
for k in (0,1):
 a=np.load(A.parent/f'P301/{k}.npz');b=np.load(A.parent/f'P302/{k}.npz');c=np.load(A.parent/f'P342/{k}.npz');h=a['h'];y=a['y'];src=c['src'];r=c['rank'];ap=b['ap'].astype(float);w=set(a['w']);assert np.array_equal(y,c['y']) and np.array_equal(y,b['y'])
 keep=[];pairs=[];sums=[];n=0
 for i in np.flatnonzero(r>512):
  others=np.flatnonzero((src==src[i])&(r<=512));n+=int(bool(len(others)));obs=[]
  for j in others:
   assert y[i]==y[j] and r[j]>0
   shared,ii,jj=np.intersect1d(h[i],h[j],return_indices=True);m=~np.isin(shared,list(w));shared=shared[m];ii=ii[m];jj=jj[m]
   if len(shared)<2:continue
   u,v=np.triu_indices(len(shared),1);d=ap[:,shared[u],y[i]]-ap[:,shared[v],y[i]];weights=abs(d[::-1]);tot=weights.sum(1,keepdims=True)
   if tot.min()<=0:continue
   def calc(ord):
    s=50*(1+np.sign(d)*np.sign(ord[v]-ord[u]));return (s*weights/tot).sum(1).mean(),s.mean()
   x,z=calc(ii);p,q=calc(jj);obs.append([len(shared),x,p,z,q,c['weighted'][i],c['weighted'][j]]);pairs.append([i,j,len(shared)])
  if obs:keep.append(i);sums.append(np.mean(obs,axis=0))
 keep=np.array(keep);t=np.array(sums);np.savez_compressed(A/f'{k}.npz',keep=keep,pairs=pairs,t=t)
 for j,role in enumerate(['matched','equal','own']):
  l,m=t[:,1+2*j:3+2*j].T;row=[k+1,len(keep),n,len(np.unique(src[keep])),len(pairs),t[:,0].mean(),role,l.mean(),m.mean(),*ci(l-m,y[keep])[:3],*ci(l-m,src[keep])[1:3]];rows.append(row);print(*[round(x,3) if isinstance(x,float) else x for x in row])
table(A/'common.csv',rows)
