from audit import *
rows=[['split','group','n','DD','first','second','third','fifth','no_name','none','one','multiple','share_lost','half_loss_margin','lo','hi','mass_none','mass_one','mass_multiple']]
for k in range(2):
 t=np.load(A.parent/'P301'/f'{k}.npz');z=np.load(A.parent/'P302'/f'{k}.npz');r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];y=z['y'];n=len(y);assert np.array_equal(y,t['y']);h=t['h'];truth=t['w'][y];dd=z['x'][:,:,0].astype('f8')*100;u=z['ap'][:,h,y[:,None]].astype('f8')*100
 rank=np.argsort(-u,axis=-1,kind='stable');act=np.take_along_axis(u[::-1],rank,axis=-1);assert np.allclose(act[:,:,0],z['x'][:,:,3]*100,atol=1e-5)
 no=np.where(h==truth[:,None],-np.inf,u).argmax(-1);skip=np.take_along_axis(u[::-1],no[:,:,None],axis=-1)[:,:,0].mean(0)
 count=((u>dd[::-1,:,None]+20).all(0)).sum(-1);dd=dd.mean(0);a=act.mean(0);gain=a[:,0]-dd;loss=a[:,0]-a[:,1]
 for tag,ok in [('all',np.ones(n,bool)),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  groups=[count==0,count==1,count>=2];row=[k+1,tag,int(ok.sum()),dd[ok].mean(),*a[ok].mean(0)[[0,1,2,4]],skip[ok].mean(),*[int((ok&g).sum()) for g in groups],loss[ok].mean()/gain[ok].mean(),*ci((loss-.5*gain)[ok],y[ok])[:3],*[np.maximum(gain[ok&g],0).sum()/n for g in groups]];rows.append(row);print(k+1,tag,np.round(row[2:],3))
table(A/'redundancy.csv',rows)
