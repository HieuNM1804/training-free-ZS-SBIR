from audit import *
rows=[['split','subset','n','arm','ap','delta','lo','hi','won','classes','up','down','agree','retained']]
for k in (0,1):
 p=A/'halves274a'/str(k)
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);a,b,u=read(A.parent/f'P261/word261a/{k}')
 assert all(m[i]==a[i] for i in ['gallery','indices','model','qsha','psha']) and np.array_equal(y,b)
 assert np.max(np.abs(x[:,:,0]-u[:,:,0]))<.001
 z=np.concatenate([np.load(p/f)['halves'] for f,h in json.loads((p/'checksums.json').read_text())])*100;assert z.shape==(len(y),2,37)
 r=z[:,:,1].mean(1);t=z[:,:,5:];ix=t.argmax(2);aa=(ix[:,0]==ix[:,1]);print('split,fold0,full',k+1,m['fold0'],x[:,1,0].mean());
 for label,mask in [('all',y>=0),('hard',x[:,1,0]<20),('easy',x[:,1,0]>80)]:
  oracle=t.max(2).mean(1);real=np.take_along_axis(t,ix[:,::-1,None],axis=2).mean((1,2))
  for name,z0 in [('route',r),('first',t[:,:,0].mean(1)),('same',oracle),('other',real)]:
   row=[k+1,label,int(mask.sum()),name,z0[mask].mean(),*ci((z0-r)[mask],y[mask]),aa[mask].mean(),(real-r)[mask].mean()/(oracle-r)[mask].mean()];rows.append(row)
   if label=='all':print(name,np.round(row[4:8],3),np.round(row[-2:],3))
if len(rows)>1:table(A/'validation.csv',rows)
