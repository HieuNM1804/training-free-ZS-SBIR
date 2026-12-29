from audit import *
rows=[['split','arm','stratum','n','pp','lo','hi','classes_plus','classes','gross_gain','gross_loss']]
for k in (0,1):
 z=np.load(A/f'p683{k}.npz');v=z['v'];y=z['y'];a=v[0,:,1]
 for i,name in [(1,'P376'),(2,'FP')]:
  c=v[i,:,1];x=(c[:,0]-a[:,0])*100;old=a[:,3]>0;new=c[:,3]>0
  up=(c[:,12]>=0)&(c[:,13]>0);down=(c[:,12]<0)&(c[:,13]<=0);mixed=(c[:,12]<0)&(c[:,13]>0);same=(c[:,12]==0)&(c[:,13]==0)
  assert np.all(up.astype(int)+down+mixed+same==1) and np.max(abs(x[same]),initial=0)<1e-8
  groups=dict(lost=old&~new,found=new&~old,both=old&new,neither=~old&~new,zero=old^new,up=up,down=down,mixed=mixed,same=same,both_up=old&new&up,both_down=old&new&down,both_mixed=old&new&mixed)
  for tags in [('lost','found','both','neither'),('up','down','mixed','same')]:assert np.array_equal(sum(x*groups[tag] for tag in tags),x)
  for key,mask in groups.items():
   r=[k+1,name,key,mask.sum(),*ci(x*mask,y)];rows.append(r)
   if i==2:print(*r[:4],np.round(r[4:7],5))
table(A/'results684.csv',rows)
