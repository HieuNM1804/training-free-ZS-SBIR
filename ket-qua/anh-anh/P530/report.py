from audit import *
rows=[['ext','group','metric','comparison','n','mean','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P529/terms{k}.npz');y=a['y'];assert all(np.array_equal(a[c],b[c])for c in ('y','w','idx','psha','qsha'));assert np.array_equal(a['scores'][:,:,[0,1,6]],b['scores'][:,:,[0,1,6]])
 for z in ('hit','ranks'):assert np.array_equal(a[z][:,[0,1,4,6]],b[z][:,[0,1,5,6]])
 err=abs(a['scores'][:,:,4]-b['scores'][:,:,5]);print('shifted comparator',k,err.max(),err.mean());assert err.max()<2e-5
 t,w,m,c=a['detail'].transpose(1,0,2).astype(float);h=100.*a['hit'];s=100.*a['scores'][:,k].astype(float);r=a['ranks'][:,0]
 for tag,g in [('near',(r>32)&(r<=512)),('deep',r>512)]:
  g&=a['w']>=0;print(k,tag,g.sum(),h[g].sum(0)/100,s[g].mean(0).round(3))
  for name,v in [('AP',s),('hit',h),('target',t-m),('cut',c-m),('net',t-c)]:
   for j,f in enumerate(['runner','32','adjacent','mean'],2):
    row=[k+1,tag,name,f,g.sum(),*ci((v[:,1]-v[:,j])[g],y[g])];rows.append(row)
    if tag=='deep' and f in ('runner','mean'):print(name,f,np.round(row[5:8],4))
table(A/'effects.csv',rows)
