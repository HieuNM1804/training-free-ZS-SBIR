from audit import *
rows=[['split','cut','method','n','C','true','other','delta','L','H','mean_abs_log2_difference','reuse','loo_min','loo_max']]
for k in [0,1]:
 z=np.load(A/f'{k}.npz');y=z['y'];idx=np.arange(len(y));w=z['w'];r=z['r'].astype(float);h=z['h'];rank=r[idx,y];ok=w[y]>=0
 for cut in [32,512,2048]:
  for name in ['closest','band_5pct','bracket']:
   rec=[];allref=[]
   for i in np.flatnonzero(ok&(rank>cut)):
    c=y[i];dst=np.log2(r[:,c]/rank[i]);refl=(y!=c)&(r[:,c]>cut)
    if not np.any(refl):continue
    if name=='closest':keep=refl&(abs(dst)==abs(dst[refl]).min())
    if name=='band_5pct':keep=refl&(abs(dst)<=np.log2(1.05))
    if name=='bracket':
     if not (np.any(refl&(dst<=0)) and np.any(refl&(dst>=0))):continue
     keep=refl&((dst==dst[refl&(dst<=0)].max())|(dst==dst[refl&(dst>=0)].min()))
    if not keep.any():continue
    allref.extend(np.where(keep)[0]);rec.append([c,h[i,c],h[keep,c].mean(),abs(dst[keep]).mean()])
   c,a,b,dist=np.array(rec).T;delta=100*(a-b);loo=[np.mean(delta[c!=j]) for j in np.unique(c)];row=[k+1,cut,name,len(rec),len(set(c)),100*a.mean(),100*b.mean(),*ci(delta,c)[:3],dist.mean(),len(allref)-len(set(allref)),min(loo),max(loo)];rows.append(row);print(k+1,cut,name,len(c),np.round(row[5:11],3))
table(A/'tight.csv',rows)
