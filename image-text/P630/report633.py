from audit import *
rows=[['split','method','AP','p200','delta_vs_DD','lo','hi','wins','classes','gross_up','gross_down']]
for k in [0,1]:
 z=np.load(A/f'd633{k}.npz');v=z['scores']*100;y=z['y'];assert v.shape==([1000,840][k],3,6) and np.isfinite(v).all();assert max(z['checks'])<2e-5
 old=np.load(A/f'd630{k}.npz');assert np.array_equal(z['idx'],old['idx']) and np.array_equal(y,old['y']);assert np.array_equal(z['scores'][:,:,[0,5]],old['scores'][:,:,:2]);print('shift',z['munorm'])
 for i,n in enumerate(['DD','mean','unit','reverse','photo','P376']):
  row=[k+1,n,v[:,0,i].mean(),v[:,1,i].mean(),*ci(v[:,0,i]-v[:,0,0],y)];rows.append(row);print(k,n,np.round(row[2:7],5))
table(A/'results633.csv',rows)
