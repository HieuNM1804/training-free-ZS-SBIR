import torch,numpy as np
T,_=torch.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True);T=T.numpy();assert np.max(abs(np.linalg.norm(T,axis=1)-1))<1e-5
z=np.load('in309.npz');h=z['h'];v=z['v'];y=z['y'];lo,hi=np.triu_indices(32,1);bins=lo//8*4+hi//8;res=[]
for pos in range(0,len(y),256):
 sl=slice(pos,pos+256);a=T[h[sl]];c=(a@a.transpose(0,2,1))[:,lo,hi];left=v[:,sl,lo];right=v[:,sl,hi];valid=(left[0]==left[1])&(right[0]==right[1]);same=left==right;good=left==y[sl,None];out=[]
 for stable in [False,True]:
  keep=valid if stable else True
  for ref in [same&good,~same]:
   acc=[]
   for b in np.unique(bins):
    tmp=[]
    for mask in [keep&same&~good,keep&ref]:
     m=mask&(bins==b);n=m.sum(-1);tmp.append(np.where(n,(c*m).sum(-1)/np.maximum(n,1),np.nan))
    acc.append(tmp[0]-tmp[1])
   a1=np.stack(acc);out.append(np.nansum(a1,axis=(0,1))/np.maximum(1,(~np.isnan(a1)).sum((0,1)))+np.where(np.isnan(a1).all((0,1)),np.nan,0))
 res.append(np.stack(out,1))
np.savez_compressed('geom309.npz',d=np.vstack(res),y=y,r=z['r']);print(len(y))
