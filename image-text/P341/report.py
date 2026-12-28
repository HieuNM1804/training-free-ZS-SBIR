from audit import *
rows=[['split','set','n','uniform','weighted','L','H','gain','lo','hi','agreement','coin','cl','ch']]
for k in range(2):
 a=np.load(A.parent/f'P301/{k}.npz');z=np.load(A.parent/f'P302/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];h=a['h'];y=a['y'];w=a['w'];assert np.array_equal(y,z['y']);m=~np.isin(h,w);i,j=np.triu_indices(32,1);values=[];ap=z['ap']
 for b in range(0,len(h),512):
  t=slice(b,b+512);keep=m[t][:,i]&m[t][:,j];p=ap[:,h[t],y[t,None]].astype('f8');d=p[:,:,i]-p[:,:,j];u=keep/keep.sum(1,keepdims=True);v=abs(d[::-1])*keep;assert (v.sum(-1)>0).all();v/=v.sum(-1,keepdims=True);correct=50*(1+np.sign(d));f=lambda q:q.sum(2).mean(0)
  values.append(np.stack([f(u*correct),f(v*correct),f(v*50*(1+np.sign(d)*np.sign(d[::-1]))),f(u*d*50)],1))
 u,v,c,s=np.vstack(values).T
 for tag,g in [('all',y>=0),('in32',(r>0)&(r<=32)),('deep',r>512),('missing',r<0)]:
  stat=lambda a:ci(a[g],y[g])[:3];row=[k+1,tag,g.sum(),u[g].mean(),*stat(v),*stat(v-u),c[g].mean(),*stat(s)];rows.append(row);print(tag,np.round(row[2:],3))
table(A/'order.csv',rows)
