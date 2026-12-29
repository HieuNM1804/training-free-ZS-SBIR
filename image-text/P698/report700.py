from audit import *
rows=[['split','order','selector','metric','DD','held_out','gain','lo','hi','wins','n','up','down','fraction_word','agreement']];ok=[]
for k in (0,1):
 z=np.load(A/f'p700{k}.npz');p=np.load(A/f'p698{k}.npz');x=z['v'].astype('f8')*100;v=p['v'];y=z['y'];idx=np.arange(len(y));err=abs(z['full']-np.c_[v[:,0],v[:,6:38]]).max();print('replay',err,'split',np.bincount(z['split']));assert err<2e-5 and x.shape==(len(y),4,33,4) and np.isfinite(x).all() and np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx'])
 for s,rule in enumerate(['KD','raw']):
  a,b=x[:,s*2],x[:,s*2+1];dd=(a[:,0]+b[:,0])/2
  for kind,j in [('AP',0),('fixed',2),('all',3)]:
   u=a[:,:,j].argmax(1);w=b[:,:,j].argmax(1);test=(b[idx,u]+a[idx,w])/2
   for h,name in enumerate(['AP','P200','fixed','all']):
    r=[k+1,rule,kind,name,dd[:,h].mean(),test[:,h].mean(),*ci(test[:,h]-dd[:,h],y),((u!=0).mean()+(w!=0).mean())/2,(u==w).mean()];rows.append(r)
    if kind=='AP':
     print(k+1,rule,name,np.round(r[4:9],4),np.round(r[-2:],3));ok.append(r[7]>0 and (name!='AP' or r[6]>4))
    elif not s and h==0:print('AP under',kind,np.round(r[4:9],4))
print('gate',all(ok));table(A/'results700.csv',rows)
