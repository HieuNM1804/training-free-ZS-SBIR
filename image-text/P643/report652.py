from audit import *
rows=[['split','q','p','metric','AP','delta','lo','hi','wins','p20','p200']];comparisons=[['split','q','p','d200_minus_dall','lo','hi','wins']]
for k in range(2):
 z=np.load(A/f'd652{k}.npz');o=np.load(A/f'd651{k}.npz');v=z['v'];y=z['y'];assert all(np.array_equal(z[f],o[f]) for f in ['idx','y','pairs']);assert max(z['checks'])<2e-5 and np.array_equal(v[:,:,3*k],o['v'][:,:,0]);assert np.array_equal(v[:,:,4],o['v'][:,:,6]);print('pass',k,z['checks'].max())
 for j,(q,p) in enumerate(z['pairs']):
  diffs=[]
  for h,depth in [(0,'all'),(3,200)]:
   x=v[:,j,h]*100;d=x-v[:,0,h]*100;diffs.append(d);r=[k+1,q,p,depth,x.mean(),*ci(d,y)[:4],5*v[:,j,h+2].mean(),v[:,j,4].mean()/2];rows.append(r)
  a=[k+1,q,p,*ci(diffs[1]-diffs[0],y)[:4]];comparisons.append(a);print(k+1,q,p,'all/200/diff',np.round([rows[-2][5],rows[-1][5],*a[3:6]],3))
table(A/'results652.csv',rows);table(A/'contrast652.csv',comparisons)
