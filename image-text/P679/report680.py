from audit import *
x=np.zeros((83,6,3));rows=[['space','pair','effect','mean','low','high','wins','classes','gross_up','gross_down']]
for k in range(2):
 z=np.load(A/f'p680{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));x[z['ids']]=z['v']
err=abs(x[:,:2]-x[:,2:4]-x[:,4:6]).max();print('error',err);assert err<1.e-12 and np.isfinite(x).all()
ok=[]
for i in range(6):
 for j,part in enumerate(['total','instance','category']):
  r=[['visual','uniform_words'][i%2],['paired','within_shuffle','difference'][i//2],part,*ci(x[:,i,j],np.arange(83))];rows.append(r);print(*r[:3],np.round(r[3:6],8),r[6]);
  if j==2 and i not in [2,3]:ok.append(r[4]>0 and r[6]>=56)
print('passed',ok);table(A/'results680.csv',rows)
