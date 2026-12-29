from audit import *
x=np.empty((83,32,2,5));rows=[['reference','variant','base','AP','delta','lo','hi','wins']]
for k in [0,1]:
 z=np.load(A/f'd642{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));x[z['ids']]=z['v']
assert np.isfinite(x).all();names=['DD','midpoint','full','oracle_within','oracle_between'];y=np.repeat(np.arange(83),32)
for h,tag in enumerate(['all','other']):
 v=x[:,:,h].reshape(-1,5)*100
 for i,j in [(1,0),(2,1),(3,1),(4,1),(3,2),(4,2)]:
  r=[tag,names[i],names[j],v[:,i].mean(),*ci(v[:,i]-v[:,j],y)[:4]];rows.append(r);print(*r[:3],np.round(r[3:],5))
table(A/'results642.csv',rows)
