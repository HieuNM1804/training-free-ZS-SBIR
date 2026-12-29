from audit import *
rows=[['ext','order','event','estimate','lo','hi','wins','classes','up','down']];gate=[]
for k in (0,1):
 z=np.load(A.parent/'P698'/f'p705{k}.npz');p=np.load(A.parent/'P698'/f'p700{k}.npz');w=z['w'].astype(int);y=z['y'];ii=np.arange(len(y));assert np.array_equal(p['idx'],z['idx']) and np.array_equal(y,p['y']);print('size',k,w.shape)
 for j,scale in enumerate(['KD','raw']):
  x=p['v'][:,2*j:2*j+2,:,0].astype(float)*100;folds=[];errors=[]
  for f in [0,1]:
   a=x[:,f];b=x[:,1-f];sel=np.zeros(len(y),int);freq=sel.copy()
   for c in np.unique(y):
    m=ii[y==c];words,inv,cnt=np.unique(w[m].flatten(),return_inverse=True,return_counts=True);h=a[m,1:].flatten();v=np.full(len(cnt),-np.inf);np.maximum.at(v,inv,h);errors.append(abs(h-v[inv]).max());inv=inv.reshape(-1,32)
    for i,r in zip(m,inv):
     support=cnt.copy();support[r]-=1;order=np.lexsort((words,-support,-v));best=order[support[order]>0][0];sel[i]=np.where(r==best)[0][0]+1 if best in r else 0;freq[i]=support[r].argmax()+1
   d=b[:,0];best=b[ii,a.argmax(1)];u=b[ii,sel];op=np.where(a[ii,sel]>a[:,0],u,d);freqap=np.where(a[ii,freq]>a[:,0],b[ii,freq],d);yes=sel>0
   folds.append(np.stack([yes*100,u-d,op-d,best-d,freqap-d,(best-d)*~yes,(best-op)*yes,(best-d)*yes]))
  assert max(errors)<1e-6;print('identity error',max(errors));v=np.mean(folds,axis=0);assert abs(v[2]+v[5]+v[6]-v[3]).max()<1e-9
  for tag,u in zip(['coverage','forced','optional','query','frequency','absence','present_loss','available'],v):
   r=[k+1,scale,tag,*ci(u,y)];rows.append(r);print(*r[:3],np.round(r[3:6],4))
  if not j:gate.append(v[2].mean()>=max(4,.5*v[3].mean()))
table(A/'results709.csv',rows);print('gate',gate)
