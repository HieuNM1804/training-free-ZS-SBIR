import json,torch,numpy as np
from sklearn.metrics import roc_auc_score
from geometry import read,p,neighbors
yn,v,_=read('photo');sn,x,f=read('sketch')
t=torch.load(p/'photo.pt').cuda();source=torch.load(p/'drawing.pt').cuda()
model=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cuda').eval()
tau=float(model.logit_scale.detach().exp())
out={}
for split,cs in json.loads((p/'classes.json').read_text()).items():
 g=[i for i,c in enumerate(yn) if c in cs];q=[i for i,c in enumerate(sn) if c in cs]
 labels=torch.tensor([cs.index(yn[i]) for i in g],device='cuda');truth=torch.tensor([cs.index(sn[i]) for i in q],device='cuda')
 bank=(tau*(v[g]@t.T)).softmax(1)
 query=((tau*(x[q]@source.T)).softmax(1)+(tau*(f[q]@source.T)).softmax(1))/2
 ix=neighbors(v[g]);records=[]
 gallery=v[g];close=[]
 eye=torch.eye(64,dtype=torch.bool,device='cuda')
 for ids in ix.split(96):
  z=gallery[ids];close.append((z@z.transpose(1,2)).masked_fill(eye,-2).amax((1,2)))
 close=torch.cat(close)
 for i in range(0,len(q),128):
  sl=slice(i,i+128);sim=query[sl]@bank.T
  scores,order=sim.topk(200);hit=labels[order]==truth[sl,None]
  rr,cc=((hit[:,1:]!=hit[:,:-1])&(scores[:,:-1]>scores[:,1:])).nonzero(as_tuple=True)
  a=order[rr,cc];b=order[rr,cc+1]
  sign=torch.where(hit[rr,cc],1,-1)
  d=(sim[rr[:,None],ix[a]]-sim[rr[:,None],ix[b]]).double()*sign[:,None]
  total=d.sum(1);sorted_d=d.sort(dim=1,descending=True).values
  for tag,mask in [('corrected',(sign<0)&(total>0)),('broken',(sign>0)&(total<0))]:
   pos=sorted_d if tag=='corrected' else -sorted_d.flip(1)
   # Only the first crossing counts: negative tail can raise remaining margin again.
   need=((total.abs()[:,None]-pos.cumsum(1))<=1e-14).int().argmax(1)+1
   records.append(torch.stack((total[mask].abs()/64,need[mask],torch.maximum(close[a],close[b])[mask],torch.full_like(need[mask],int(tag=='corrected'))),1).cpu().numpy())
 z=np.concatenate(records);out[split]={}
 for arm,sub in [('all',z),('without_extremely_similar_donors',z[z[:,2]<.98])]:
  bins=np.searchsorted(np.quantile(sub[:,0],np.arange(1,101)/101),sub[:,0])
  pairs=[];weights=[]
  for k in np.unique(bins):
   u=sub[bins==k];y=u[:,3]
   if len(np.unique(y))!=2:continue
   pairs.append(roc_auc_score(y,u[:,1]));weights.append(min(sum(y),sum(1-y)))
  out[split][arm]={'n':len(sub),'corrected':int(sub[:,3].sum()),'pooled_auc':roc_auc_score(sub[:,3],sub[:,1]),'within_margin_auc':np.average(pairs,weights=weights),'bins':len(weights)}
print(json.dumps(out))
