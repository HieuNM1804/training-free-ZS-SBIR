from audit import *
def read_run(k):
 z=[np.load(A/f'd{k}{i}.npz') for i in (0,1)]
 ids=np.concatenate([u['ids']for u in z]);assert np.array_equal(np.sort(ids),np.arange(83))
 H=np.concatenate([u['h']for u in z])[ids.argsort()];assert (H.sum(-1)==50).all()
 assert all(H[j,...,j].max()==0 for j in range(83))
 t=H==H.max(-1,keepdims=True)
 return t/t.sum(-1,keepdims=True),np.concatenate([u['ap']for u in z])[ids.argsort()]*100
q,ap=read_run(600);p,_=read_run(602);assert q.shape==(83,16,2,2,83) and p.shape==(83,16,2,83)
rows=[['method','condition','n','exact','control','delta','lo','hi','wins','classes','gain','loss']]
for j,n in enumerate(['FP','DD']):
 a=q[:,:,:,j];b=p[:,:,j];c=(b.sum(1,keepdims=True)-b)/15
 for name,query,mask in [('all',a,np.ones_like(ap[:,:,:,j],dtype=bool)),('low',a,ap[:,:,:,j]<20),('triple',a.prod(2,keepdims=True),np.ones_like(ap[:,:,:1,j],dtype=bool))]:
  same=(query*b[:,:,None,:]).sum(-1)[mask]*100;other=(query*c[:,:,None,:]).sum(-1)[mask]*100
  labels=np.nonzero(mask)[0];row=[n,name,len(same),same.mean(),other.mean(),*ci(same-other,labels)];rows.append(row);print(*row[:3],np.round(row[3:10],3))
table(A/'d602.csv',rows)
