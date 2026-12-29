from audit import *
rows=[['ext','scale','estimate','mean','lo','hi','wins','classes','up','down']]
for k in (0,1):
 z=np.load(A/f'p700{k}.npz');v=z['v'].astype('f8')*100;y=z['y'];ix=np.stack([np.where(y==c)[0] for c in np.unique(y)]);assert ix.shape[1]==40
 for j,scale in enumerate(['KD','raw']):
  res=[]
  for f in range(2):
   a=v[ix,2*j+f,:,0];b=v[ix,2*j+1-f,:,0];w=a[:,:,1:].argmax(2)+1
   def sel(x):return np.take_along_axis(x,w[:,:,None],2)[:,:,0]
   d=b[:,:,0];p=sel(b);q=sel(a);r=a[:,:,0];out=[]
   for name,u,h in [('words',p,q),('DD',d,r)]:
    diff=u[:,None,:]-d[:,:,None];decision=h[:,None,:]>r[:,:,None];gain=diff*decision;reg=diff.clip(0)-gain
    def avg(x):return x.mean((1,2))*40/39-x.diagonal(axis1=1,axis2=2).mean(1)/39
    def own(x):return x.diagonal(axis1=1,axis2=2).mean(1)
    def excess(x):return avg(x)-own(x)
    assert abs(excess(diff)).max()<1e-10 and abs(excess(gain)-.5*excess(abs(diff))+excess(reg)).max()<1e-10
    out.append(np.stack([avg(diff),own(gain),avg(gain),excess(gain),.5*excess(abs(diff)),excess(reg),avg(reg),own(reg)]))
   res.append(out)
  for typ,obs in zip(['words','DD'],np.mean(res,axis=0)):
   for col,x in zip(['forced','own','donor','advantage','separation','regret_diff','donor_regret','own_regret'],obs):
    r=[k+1,scale,typ+'_'+col,*ci(x,np.arange(len(ix)))];rows.append(r)
    if scale=='KD':print(k+1,r[2],np.round(r[3:6],4))
table(A/'results702.csv',rows)
