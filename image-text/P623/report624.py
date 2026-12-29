from audit import *
x=np.empty((83,4,3))
for k in [0,1]:
 z=np.load(A/f'd624{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));x[z['ids']]=z['v']
assert np.isfinite(x).all();rows=[['stat','method','mean','lo','hi','winning_classes']]
for j,name in enumerate(['cross','energy1','energy2']):
 a,b,c,d=x[:,:,j].T
 for key,y in [('all',a),('axes',b),('residual',a-b),('same',c),('other',d),('difference',c-d)]:
  row=[name,key,*ci(y,np.arange(83))[:4]];rows.append(row);print(name,key,np.round(row[2:],7))
table(A/'results624.csv',rows)
