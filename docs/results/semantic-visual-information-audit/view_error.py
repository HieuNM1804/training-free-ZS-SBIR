import torch,json,numpy as np
from geometry import read,p
from sklearn.metrics import roc_auc_score
yn,v,_=read('photo');sn,x,f=read('sketch')
t=torch.load(p/'photo.pt').cuda();source=torch.load(p/'drawing.pt').cuda()
model=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cuda').eval()
tau=float(model.logit_scale.detach().exp())
results={}
for split,cs in json.loads((p/'classes.json').read_text()).items():
 g=[i for i,c in enumerate(yn) if c in cs];q=[i for i,c in enumerate(sn) if c in cs]
 labels=torch.tensor([cs.index(yn[i]) for i in g],device='cuda');truth=torch.tensor([cs.index(sn[i]) for i in q],device='cuda')
 bank=(tau*(v[g]@t.T)).softmax(1)
 A=(tau*(x[q]@source.T)).softmax(1);B=(tau*(f[q]@source.T)).softmax(1)
 records=[]
 for i in range(0,len(q),192):
  sl=slice(i,i+192);a=A[sl]@bank.T;b=B[sl]@bank.T;avg=((A[sl]+B[sl])*.5)@bank.T
  scores,order=avg.topk(200);hit=labels[order]==truth[sl,None]
  diff=(a-b).gather(1,order).diff(dim=1).abs()
  mask=(hit[:,1:]!=hit[:,:-1])&(scores[:,:-1]>scores[:,1:])
  rr,cc=mask.nonzero(as_tuple=True)
  records.append(torch.stack([rr+i,cc,-scores.diff(dim=1)[mask],diff[mask],hit[:,1:][mask]],1).double().cpu().numpy())
 z=np.concatenate(records); chunks=[]
 for j in range(4):
  m=(z[:,1]//50==j); cuts=np.unique(np.quantile(z[m,2],np.arange(1,20)/20))
  idx=np.searchsorted(cuts,z[m,2]);zz=z[m]
  for k in np.unique(idx):
   u=zz[idx==k]; y=u[:,4]
   if len(np.unique(y))==2:chunks.append((len(u),roc_auc_score(y,u[:,3])))
 weights,aucs=np.array(chunks).T
 results[split]={'queries':len(q),'queries_with_pairs':len(np.unique(z[:,0])),'pairs':len(z),'inverted_pairs':int(z[:,4].sum()),'strata':len(chunks),'pairs_in_auc':int(weights.sum()),'pooled_auc':roc_auc_score(z[:,4],z[:,3]),'stratified_auc':float(np.average(aucs,weights=weights))}
print(json.dumps(results))
