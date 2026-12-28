from audit import *
rows=[['split','sample','choice','n','kd','raw_same_choice','raw_best','P','net_enter200','hit_atleast_50','delta','lo','hi','wins','classes','up','down']]
for k in range(2):
 p=A/'random263a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);x[:,:,4:]/=100;ref=x[:,1,0];n=len(y);r=np.arange(n)
 for name,g in [('all',ref>=0),('hard',ref<20),('mid',(ref>=20)&(ref<80)),('strong',ref>=80)]:
  for opts,c in [('route',[1]),('first',[5]),('32',[*range(5,37)]),('route_or_32',[1,*range(5,37)]),('remove1',[2])]:
   a=x[:,c];z=a[r,a[:,:,0].argmax(1)][g];row=[k+1,name,opts,g.sum(),z[:,0].mean(),z[:,3].mean(),a[g,:,3].max(1).mean(),z[:,1].mean(),(z[:,6]-z[:,7]).mean(),(z[:,0]>=50).sum(),*ci(z[:,0]-ref[g],y[g])];rows.append(row)
   if name in ('all','hard'):print(row[:3],np.round(row[3:11],2))
if len(rows)>1:table(A/'transfer.csv',rows)
