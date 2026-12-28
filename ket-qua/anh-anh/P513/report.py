from audit import *
rows=[['ext','metric','pairs','mean','lo','hi','valid_draws']]
for k in range(2):
 a=np.load(A/f'pairs{k}.npz')['rows'];n=len(a);j,h=a[:,2:4].astype(int).T;assert np.all(j!=h)and len(np.unique(a[:,:2]))==2*n
 c=max(j.max(),h.max())+1;B=np.random.default_rng(42).multinomial(c,[1/c]*c,size=10000);counts=np.bincount(c*j+h,minlength=c*c).reshape(c,c);boot=lambda v:np.sum((B@v)*B,1);den=boot(counts);mask=den>0
 def stat(name,x):
  values=np.bincount(c*j+h,weights=100*x,minlength=c*c).reshape(c,c);z=boot(values)[mask]/den[mask];row=[k+1,name,n,100*x.mean(),*np.percentile(z,[2.5,97.5]),int(mask.sum())];rows.append(row);print(row[:3],np.round(row[3:],3))
 for i,name in enumerate(['first','common','independent','separate','different'],5):stat(name,a[:,i])
 stat('independent-common',a[:,7]-a[:,6]);stat('separate-independent',a[:,8]-a[:,7])
table(A/'effects.csv',rows)
