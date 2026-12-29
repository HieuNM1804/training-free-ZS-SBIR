from audit import *
rows=[['ext','order','metric','contrast','delta','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'p700{k}.npz');y=z['y'];v=z['v'].astype('f8')*100;ids=np.stack([np.where(y==c)[0] for c in np.unique(y)]);assert ids.shape[1]==40;flat=ids.flatten();yy=y[flat]
 for j,scale in enumerate(['KD','raw']):
  both=[]
  for f in [0,1]:
   a=v[ids,2*j+f];b=v[ids,2*j+1-f];w=a[:,:,1:,0].argmax(2)+1;ix=np.arange(len(ids))[:,None];ii=np.arange(40);word=b[ix,ii,w];s=a[ix,ii,w,0];take=s[:,None,:]>a[:,:,0,0,None];val=np.where(take[...,None],word[:,None,:,:],b[:,:,0,None,:]);own=val[:,ii,ii];don=(val.sum(2)-own)/39;other=(word.sum(1,keepdims=True)-word)/39
   assert np.allclose(own,b[ix,ii,a[:,:,:,0].argmax(2)])
   both.append(np.stack([b[:,:,0],own,don,word,other]))
  a,b,c,d,e=np.mean(both,axis=0).reshape(5,-1,4);assert abs(d-e).mean()>0 and abs((d-e).mean(0)).max()<1e-10
  for n,tag in enumerate(['AP','P200','fixed','all']):
   for name,u in [('own-DD',b-a),('donor-DD',c-a),('own-donor',b-c),('forced_own-donor',d-e)]:
    r=[k+1,scale,tag,name,*ci(u[:,n],yy)];rows.append(r)
    if n==0:print(*r[:4],np.round(r[4:7],5))
table(A/'results701.csv',rows)
