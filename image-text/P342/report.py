from audit import *
rows=[['split','set','n','sources','rate','control','difference','lo_class','hi_class','lo_src','hi_src','hit32','hit32_control']]
for k in range(2):
 a=np.load(A.parent/f'P301/{k}.npz');z=np.load(A.parent/f'P302/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];h=a['h'];y=a['y'];w=a['w'];assert np.array_equal(y,z['y']);m=~np.isin(h,w);i,j=np.triu_indices(32,1);values=[];ap=z['ap']
 for b in range(0,len(h),512):
  t=slice(b,b+512);keep=m[t][:,i]&m[t][:,j];p=ap[:,h[t],y[t,None]].astype('f8');d=p[:,:,i]-p[:,:,j];u=keep/keep.sum(1,keepdims=True);v=abs(d[::-1])*keep;assert (v.sum(-1)>0).all();v/=v.sum(-1,keepdims=True);correct=50*(1+np.sign(d));f=lambda q:q.sum(2).mean(0)
  values.append(np.stack([f(u*correct),f(v*correct),f(v*50*(1+np.sign(d)*np.sign(d[::-1]))),f(u*d*50)],1))
 u,v,c,s=np.vstack(values).T
 src=np.load(A.parent/f'P291/source{k}.npz');assert np.array_equal(src['y'],y);idx=np.unique(src['src'],return_inverse=True)[1];deep=r>512;hit=(r>0)&(r<=32)
 def sm(a,ids=idx):return np.bincount(ids,weights=a)[ids]
 n=sm(np.ones(len(y)));nc=sm(np.ones(len(y)),y);assert (nc>n).all()
 def sib(a):return (sm(a)-a)/np.maximum(1,n-1)
 def other(a):return (sm(a,y)-sm(a))/(nc-n)
 def good(a):return sm(a*~deep)/np.maximum(1,sm(~deep))
 for tag,g,u1,u0,h1,h0 in [('sibling',deep&(n>1),sib(v),other(v),sib(hit),other(hit)),('self',deep&(n>1),v,other(v),hit,other(hit)),('within',deep&(sm(~deep)>0),v,good(v),hit,good(hit))]:
  stat=lambda ids:ci((u1-u0)[g],ids[g])[:3]
  row=[k+1,tag,g.sum(),len(np.unique(idx[g])),u1[g].mean(),u0[g].mean(),*stat(y),*stat(idx)[1:],100*h1[g].mean(),100*h0[g].mean()];rows.append(row);print(k+1,tag,np.round(row[2:],3))
 assert abs(v[deep].mean()-[51.084,51.033][k])<.001
 np.savez_compressed(A/f'{k}.npz',weighted=v,uniform=u,consistency=c,y=y,src=idx,rank=r)
table(A/'sibling.csv',rows)
