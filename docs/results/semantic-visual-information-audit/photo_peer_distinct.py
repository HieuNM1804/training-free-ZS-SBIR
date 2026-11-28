import torch,json,numpy as np
from geometry import read,p
from sklearn.metrics import roc_auc_score
yn,v,_=read('photo');sn,x,f=read('sketch')
t=torch.load(p/'photo.pt').cuda();source=torch.load(p/'drawing.pt').cuda()
model=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cuda').eval()
tau=float(model.logit_scale.detach().exp())
from collections import defaultdict
from pathlib import Path
paths=sorted(y for i in range(4) for y in torch.load(p/f'sketch-{i}.pt',weights_only=True)[0])
assert sn==[Path(y).parent.name for y in paths]
rgbpaths=sorted(y for i in range(4) for y in torch.load(p/f'photo-{i}.pt',weights_only=True)[0]);lookup={(Path(y).parent.name,Path(y).stem):i for i,y in enumerate(rgbpaths)}
results={}
for split,cs in json.loads((p/'classes.json').read_text()).items():
 g=[i for i,c in enumerate(yn) if c in cs];q=[i for i,c in enumerate(sn) if c in cs]
 labels=torch.tensor([cs.index(yn[i]) for i in g],device='cuda');truth=torch.tensor([cs.index(sn[i]) for i in q],device='cuda')
 bank=(tau*(v[g]@t.T)).softmax(1)
 A=(tau*(x[q]@source.T)).softmax(1);B=(tau*(f[q]@source.T)).softmax(1)
 groups=defaultdict(list)
 for j,num in enumerate(q):
  name=Path(paths[num]);groups[(name.parent.name,name.stem.rsplit('-',1)[0])].append(j)
 mate=[-1]*len(q)
 for ids in groups.values():
  if len(ids)>1:
   for j,k in zip(ids,ids[1:]+ids[:1]):mate[j]=k
 rng=np.random.default_rng(42)
 peer=np.full(len(q),-1,dtype=int)
 for c in cs:
  keys=[key for key in groups if key[0]==c]
  keys=[keys[k] for k in rng.permutation(len(keys))]
  for j,key in enumerate(keys):
   targets=groups[keys[(j+1)%len(keys)]]
   for k in groups[key]:peer[k]=rng.choice(targets)
 assert (peer>=0).all()
 photos=torch.tensor([lookup[(Path(paths[q[k]]).parent.name,Path(paths[q[k]]).stem.rsplit('-',1)[0])] for k in peer],device='cuda')
 photoread=(tau*(v[photos]@source.T)).softmax(1)
 records=[]
 for i in range(0,len(q),192):
  sl=slice(i,i+192);a=A[sl]@bank.T;b=B[sl]@bank.T;avg=((A[sl]+B[sl])*.5)@bank.T
  scores,order=avg.topk(200);hit=labels[order]==truth[sl,None]
  diff=(a-b).gather(1,order).diff(dim=1).abs()
  mask=(hit[:,1:]!=hit[:,:-1])&(scores[:,:-1]>scores[:,1:])
  rr,cc=mask.nonzero(as_tuple=True)
  partner=torch.tensor(mate[i:i+192],device='cuda')
  keep=partner[rr]>=0;keep &= (torch.tensor(g,device='cuda')[order[rr,cc]]!=photos[sl][rr]) & (torch.tensor(g,device='cuda')[order[rr,cc+1]]!=photos[sl][rr]);rr=rr[keep];cc=cc[keep]
  alt=((A[partner.clamp_min(0)]+B[partner.clamp_min(0)])*.5)@bank.T
  margin=scores[rr,cc]-scores[rr,cc+1]
  redraw=alt[rr,order[rr,cc]]-alt[rr,order[rr,cc+1]]
  pid=torch.as_tensor(peer[i:i+192],device='cuda')
  pp=((A[pid]+B[pid])*.5)@bank.T
  pm=pp[rr,order[rr,cc+1]]-pp[rr,order[rr,cc]]
  ps=photoread[sl]@bank.T
  cp=ps[rr,order[rr,cc+1]]-ps[rr,order[rr,cc]]
  records.append(torch.stack([rr+i,cc,margin,diff[rr,cc],hit[rr,cc+1],(redraw-margin).abs(),-redraw,pm,cp],1).double().cpu().numpy())
 z=np.concatenate(records); stats={}
 for key,col in [('flip_magnitude',3),('other_drawing_magnitude',5),('other_drawing_reversal_score',6),('different_subject_same_class',7),('same_peer_as_photo',8)]:
  au=[];ww=[]
  for j in range(4):
   u=z[(z[:,1]//50)==j];grp=np.searchsorted(np.unique(np.quantile(u[:,2],np.arange(1,20)/20)),u[:,2])
   for k in np.unique(grp):
    sub=u[grp==k]
    if len(np.unique(sub[:,4]))==2:au.append(roc_auc_score(sub[:,4],sub[:,col]));ww.append(len(sub))
  stats[key]=float(np.average(au,weights=ww))
 results[split]={'pairs':len(z),'queries':len(np.unique(z[:,0])),'auc':stats}
print(json.dumps(results))
