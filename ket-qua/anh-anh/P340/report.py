from audit import *
from numba import njit
@njit
def count(h,y,ap,ok,sg):
 n=len(y);C=ap.shape[2];cap=n*496
 key=np.empty(cap,np.int32);q=np.empty(cap,np.int32);d=np.empty(cap,np.int16);s=np.empty(cap,np.int16);m=0
 for i in range(n):
  c=y[i]
  for j in range(31):
   for k in range(j+1,32):
    a=h[i,j];b=h[i,k];u=min(a,b);v=max(a,b)
    if not(ok[u] and ok[v]):continue
    x=np.sign(ap[0,u,c]-ap[0,v,c]);z=np.sign(ap[1,u,c]-ap[1,v,c]);
    if x*z!=sg:continue
    key[m]=u*32875+v;q[m]=i;d[m]=(k-j)*(1 if a==u else -1);s[m]=x;m+=1
 ix=np.argsort(key[:m]);out=np.zeros((n,C,5),np.int64);a=0
 while a<m:
  b=a+1
  while b<m and key[ix[b]]==key[ix[a]]:b+=1
  for j in range(a,b):
   f=ix[j];i=q[f];x=s[f];v=d[f]*x
   for k in range(j+1,b):
    g=ix[k]
    if x==s[g]:continue
    l=q[g];w=-d[g]*x;sig=1+np.sign(v+w)
    for e in range(2):
     row=out[i,y[l]] if e==0 else out[l,y[i]]
     row[0]+=1;row[1]+=sig;row[2]+=(v>0 if e==0 else w>0);row[3]+=(v>0 and w>0);row[4]+=int(v+w==0)
  a=b
 return out
rows=[['split','preference','group','eligible','total','pairs','joint','direct','both','tie','shuffled','loo_min','loo_max']]
for k in (0,1):
 v=np.load(A.parent/f'P301/{k}.npz');z=np.load(A.parent/f'P302/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];y=v['y'];h=v['h'];ap=z['ap'];ok=np.ones(32875,bool);w=v['w'];ok[w[w>=0]]=False
 assert np.array_equal(y,z['y']) and np.isfinite(ap).all()
 keep=r>512;y=y[keep];h=h[keep];r=r[keep]
 for sg in [1,-1]:
  t=count(h,y,ap,ok,sg);a=t.sum(1);assert not t[np.arange(len(y)),y].any() and a[:,0].sum()%2==0
  np.savez_compressed(A/f'{k}_{sg}.npz',counts=t,y=y)
  for tag,g in [('both_deep',r>512)]:
   def stat(x,mask):
    b=x[mask&(x[:,0]>0)];return (b[:,1:]/b[:,:1]).mean(0)*[50,100,100,100]
   u=stat(a,g);l=[stat(a-t[:,i],g&(y!=i))[0] for i in np.unique(y)];print('pair-weighted',a[:,1].sum()*50/a[:,0].sum(),a[:,2].sum()*100/a[:,0].sum());row=[k+1,sg,tag,sum(g&(a[:,0]>0)),g.sum(),a[g,0].sum(),*u,100-u[0],min(l),max(l)];rows.append(row);print(*np.round(row[:2],1),tag,np.round(row[3:],2),flush=True)
table(A/'pairs.csv',rows)
