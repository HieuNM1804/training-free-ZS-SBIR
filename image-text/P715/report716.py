from audit import *
S=np.empty((83,16,2,2,4,4));P=np.empty((83,16,2,4,4));ap=np.empty((83,16,2));rows=[['block','caliper','metric','test','n','coverage','pp','lo','hi','wins','nc']];g=[]
for k in (0,1):
 z=np.load(A/f'p716{k}.npz');p=np.load(A/f'p715{k}.npz');v=np.load(A.parent/'P690'/f'p690{k}.npz');ids=z['ids'];assert np.array_equal(ids,p['ids']) and np.array_equal(ids,v['ids']) and np.array_equal(z['hashes'],p['hashes']) and z['err']<1.e-9
 S[ids]=z['ref'].reshape(-1,16,2,2,4,4);P[ids]=z['photo'].reshape(-1,16,2,4,4);ap[ids]=v['v'][0,:,0,0].reshape(-1,16,2)
 for key in ('ref','photo'):
  e=abs(z[key][:,:,0,0]-p[key][:,:,0,2]);print(k,key,'replay',e.mean(),e.max());assert e.mean()<1e-5
assert np.isfinite(S).all() and np.isfinite(P).all();d=ap[:,:,1]-ap[:,:,0];keep=abs(d)>.2;assert keep.sum()==504
c=np.repeat(np.arange(83),16).reshape(83,16)
for b in range(2):
 for j,eps in enumerate(['all','5%','1%']):
  def reduce(x):
   if j==0:return x[...,0,:3]-x[...,1,:3],np.ones(x.shape[:-2])
   n=x[...,j+1,3];assert n.min()>0;return x[...,j+1,:3]/n[...,None],n/84
  s,sc=reduce(S[:,:,:,b]);p,pc=reduce(P[:,:,b]);h=s.mean(2);u=(s[:,:,0]-s[:,:,1])*np.sign(d)[:,:,None]
  for label,x,w,f in [('weak-strong',u,keep,sc.mean(2)),('sketch-photo',h-p,d==d,np.minimum(sc.mean(2),pc)),('sketch',h,d==d,sc.mean(2)),('photo',p,d==d,pc)]:
   for i,m in enumerate(['negative_dot','shrink','energy']):
    r=[b+11,eps,m,label,w.sum(),f[w].mean(),*ci(x[:,:,i][w]*100,c[w])[:5]];rows.append(r)
    if label in ('weak-strong','sketch-photo') and i<2:
     print(*r[:4],np.round(r[5:9],5))
     if b==0 and j>0:g.append(r[5]>=.8 and r[7]>0)
print('gate',g);table(A/'results716.csv',rows)
