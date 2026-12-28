from audit import *
rows=[['ext','group','center','type','n','classes','arm','lag1','lag2','difference','real_minus_arm','lo','hi']]
for k in (0,1):
 z=np.load(A.parent/f'P370/{k}.npz');v=z['values'];y=z['y'];w=z['w'];m,yy,x=read(A.parent/f'P350/residual350a/{k}');a=np.load(A.parent/f'P376/{k}.npz');idx=m['indices'];assert np.array_equal(y,yy)and np.array_equal(w,a['w'][idx])and np.array_equal(y,a['y'][idx])
 assert v.shape==(len(y),4,2,23) and np.isfinite(v).all()
 b=v[:,:,:,1:].reshape(len(y),4,2,11,2).transpose(0,1,2,4,3)
 r=(b[...,None]>b[...,None,:]).sum(-1)+0.5*(b[...,None]==b[...,None,:]).sum(-1)-5.5
 assert np.max(abs(r.sum(-1)))==0
 for group,mask in [('covered',w>=0),('miss32',(a['ranks'][idx]>32).all(1))]:
  lab=y[mask];ok=np.bincount(lab)[lab]>1;lab=lab[ok];u=r[mask][ok];print(group,len(lab))
  for center in (1,0):
   z=u.copy()
   if center:
    for c in np.unique(lab):
     j=lab==c;z[j]=(u[j]-u[j].mean(0))*np.sqrt(j.sum()/(j.sum()-1))
   def lag(l):
    a=z[...,2:9];b=z[:,:,::-1];return (a*(b[...,2+l:9+l]+b[...,2-l:9-l])).mean((2,4))/20
   s=lag(1);t=lag(2)
   for kind,sl in [('both',[0,1]),('att',[0]),('mlp',[1])]:
    L=s[:,:,sl].mean(2);M=t[:,:,sl].mean(2);dif=L-M
    for j,tag in enumerate(['real','reflect','rotate','preserve32']):
     row=[k+1,group,center,kind,len(lab),len(set(lab)),tag,L[:,j].mean(),M[:,j].mean(),dif[:,j].mean(),*ci(dif[:,0]-dif[:,j],lab)[:3]];rows.append(row)
     if kind=='both':print(k+1,center,tag,np.round(row[7:],4))
table(A/'depth.csv',rows)
