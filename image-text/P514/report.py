from audit import *
for k in range(2):
 a=np.load(A.parent/f'P301/{k}.npz');f=np.load(A.parent/f'P302/{k}.npz');ap=f['ap'];y=a['y'];h=a['h'];w=a['w'][y];p=np.load(A.parent/f'P513/pairs{k}.npz')['rows'];rows=[];assert np.array_equal(y,f['y'])
 for i,j,c,b,n0 in p[:,:5].astype(int):
  assert c!=b and y[i]==c and y[j]==b and h[i,0]==h[j,0]
  z=np.intersect1d(h[i],h[j]);ban=[w[i],w[j]];m=~np.isin(h[i],np.r_[z,ban])&~np.isin(h[j],np.r_[z,ban]);z=z[~np.isin(z,ban)];assert len(z)==n0
  X=np.r_[z,h[i,m]];Y=np.r_[z,h[j,m]];assert len(X)==len(Y) and np.array_equal(np.intersect1d(X,Y),z)
  def ev(t,u,C):return ap[1-t,u[ap[t,u,C].argmax()],C]
  def both(L,R):return sum(float(ev(t,u,C)) for t in (0,1) for u,C in [(L,c),(R,b)])/4
  plain=both(z,z);own=both(X,Y);alt=both(Y,X);rows.append([i,j,c,b,m.sum(),plain,own,alt,own-alt,alt-plain])
 v=np.array(rows);assert np.max(abs(v[:,5]-p[:,7]))<1e-6;print('mean exclusive',v[:,4].mean());np.savez_compressed(A/f'pairs{k}.npz',rows=v)

rows=[['ext','metric','pairs','mean','lo','hi','valid_draws']]
for k in range(2):
 a=np.load(A/f'pairs{k}.npz')['rows'];n=len(a);j,h=a[:,2:4].astype(int).T;assert np.all(j!=h)and len(np.unique(a[:,:2]))==2*n
 c=max(j.max(),h.max())+1;B=np.random.default_rng(42).multinomial(c,[1/c]*c,size=10000);counts=np.bincount(c*j+h,minlength=c*c).reshape(c,c);boot=lambda v:np.sum((B@v)*B,1);den=boot(counts);mask=den>0
 def stat(name,x):
  values=np.bincount(c*j+h,weights=100*x,minlength=c*c).reshape(c,c);z=boot(values)[mask]/den[mask];row=[k+1,name,n,100*x.mean(),*np.percentile(z,[2.5,97.5]),int(mask.sum())];rows.append(row);print(row[:3],np.round(row[3:],3))
 for i,name in enumerate(['common','own','other','own-other','other-common'],5):stat(name,a[:,i])
 stat('own-common',a[:,6]-a[:,5])
table(A/'effects.csv',rows)
