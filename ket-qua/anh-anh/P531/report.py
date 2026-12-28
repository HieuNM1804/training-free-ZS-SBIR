from audit import *
rows=[['ext','group','metric','part','n','mean','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P530/terms{k}.npz');y=a['y'];assert all(np.array_equal(a[c],b[c])for c in ('y','w','idx','psha','qsha'))
 for z in ('hit','ranks','scores'):
  x=[0,1,5,6];assert np.array_equal(a[z][...,x],b[z][...,x])
 t,w,m,c=a['detail'].transpose(1,0,2).astype(float);h=100.*a['hit'];s=100.*a['scores'][:,k].astype(float);r=a['ranks'][:,0]
 for tag,g in [('near',(r>32)&(r<=512)),('deep',r>512)]:
  g&=a['w']>=0;print(k,tag,g.sum(),h[g].sum(0)/100,s[g].mean(0).round(3))
  for name,v in [('AP',s),('hit',h),('target',t-m),('cut',c-m),('net',t-c)]:
   direction=.5*(v[:,4]-v[:,1]+v[:,5]-v[:,3]);length=v[:,5]-v[:,1]-direction
   for f,col in [('dir',direction),('norm',length),('local-global',v[:,5]-v[:,2]),('local-shrunk',v[:,5]-v[:,3])]:
    row=[k+1,tag,name,f,g.sum(),*ci(col[g],y[g])];rows.append(row)
    if tag=='deep' and name in ['AP','hit','net']:print(name,f,np.round(row[5:8],3))
table(A/'effects.csv',rows)
