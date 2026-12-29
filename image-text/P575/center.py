from audit import *
def load_run(run):
 z=[np.load(A/f'd{run}{k}.npz') for k in range(2)];ids=np.concatenate([t['ids']for t in z]);assert np.array_equal(np.sort(ids),np.arange(83));return np.concatenate([t['wins']for t in z])[np.argsort(ids)]
a=load_run(589);assert np.allclose(a[:,:,:,:2],load_run(586)[:,:,:,:2]);assert a.min()>=0 and a.max()<=15
x=a.astype(float).mean(-1)*100/15
N=['FP','mean','orbit','rot180','within_orbit','rot180_q','rot180_p','orbit_q','orbit_p'];rows=[['domain','method','exact','other','effect','delta','lo','hi','wins','classes','up','down']];y=np.arange(83)
for m,domain in enumerate(['sketch','photo']):
 q,r=x[:,m,0],x[:,m,1]
 for i,v in enumerate(N):
  for name,d in [('transfer',r[:,i]-r[:,1]),('identity',q[:,i]-r[:,i]),('extra_identity',q[:,i]-r[:,i]-q[:,1]+r[:,1])]:
   line=[domain,v,q[:,i].mean(),r[:,i].mean(),name,*ci(d,y)];rows.append(line)
   if name!='identity':print(domain,v,name,np.round(line[2:4]+line[5:8],3))
table(A/'d589.csv',rows)
