from geometry import read,p
from pathlib import Path
import json,torch
yn,v,_=read('photo');sn,x,f=read('sketch')
paths=lambda role: sorted(y for i in range(4) for y in torch.load(p/f'{role}-{i}.pt',weights_only=True)[0])
sp, gp=paths('sketch'),paths('photo')
t=torch.load(p/'photo.pt').cuda();source=torch.load(p/'drawing.pt').cuda()
model=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cuda').eval()
tau=float(model.logit_scale.detach().exp());out={}
for split,cs in json.loads((p/'classes.json').read_text()).items():
 g=[i for i,c in enumerate(yn) if c in cs];q=[i for i,c in enumerate(sn) if c in cs]
 lookup={(yn[i],Path(gp[i]).stem):j for j,i in enumerate(g)}
 own=torch.tensor([lookup[(sn[i],Path(sp[i]).stem.rsplit('-',1)[0])] for i in q],device='cuda')
 lab=torch.tensor([cs.index(yn[i]) for i in g],device='cuda');truth=torch.tensor([cs.index(sn[i]) for i in q],device='cuda')
 bank=(tau*(v[g]@t.T)).softmax(1);query=((tau*(x[q]@source.T)).softmax(1)+(tau*(f[q]@source.T)).softmax(1))/2
 ranks=[];purity=[]
 for j in range(0,len(q),192):
  sl=slice(j,j+192);scores=query[sl]@bank.T;scores.scatter_(1,own[sl,None],-torch.inf)
  order=scores.argsort(dim=1,descending=True,stable=True);hits=lab[order]==truth[sl,None]
  ranks.append(hits.int().argmax(1).cpu()+1);purity.append(hits[:,:64].double().mean(1).cpu())
 rank=torch.cat(ranks);bad=rank>1
 out[split]={'queries':len(rank),'top1_wrong':int(bad.sum()),'median_first_correct_when_wrong':int(rank[bad].median()),'mean_top64_purity_when_wrong':float(torch.cat(purity)[bad].mean()),'rescued_when_wrong':{str(k):int((rank[bad]<=k).sum()) for k in (5,16,64,200)}}
print(json.dumps(out))
