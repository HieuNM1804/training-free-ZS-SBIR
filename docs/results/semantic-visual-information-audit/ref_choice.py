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
 ranks=[];purity=[];both=[];counts=[]; selected=[]
 for j in range(0,len(q),192):
  sl=slice(j,j+192);scores=query[sl]@bank.T;scores.scatter_(1,own[sl,None],-torch.inf)
  order=scores.argsort(dim=1,descending=True,stable=True);hits=lab[order]==truth[sl,None]
  vis=torch.nn.functional.normalize(x[q][sl]+f[q][sl],dim=1)@v[g].T
  vis.scatter_(1,own[sl,None],-torch.inf)
  vv=vis.argsort(dim=1,descending=True,stable=True)
  allowed=torch.ones_like(vis,dtype=torch.bool);allowed.scatter_(1,order[:,:64],False)
  extra=vv[allowed.gather(1,vv)].reshape(len(vv),-1)[:,:64]
  ev=scores.gather(1,extra);first=extra[:,0];sem=extra.gather(1,ev.argmax(1,keepdim=True)).flatten()
  selected.append(torch.stack((lab[first]==truth[sl],lab[sem]==truth[sl]),1).cpu())
  counts.append(torch.stack(((lab[extra]==truth[sl,None]).sum(1),hits[:,64:128].sum(1)),1).cpu())
  both.append(torch.stack(((lab[vv[:,:64]]==truth[sl,None]).any(1),(lab[extra]==truth[sl,None]).any(1),hits[:,64:128].any(1)),1).cpu())
  ranks.append(hits.int().argmax(1).cpu()+1);purity.append(hits[:,:64].double().mean(1).cpu())
 rank=torch.cat(ranks);bad=rank>1
 out[split]={'queries':len(rank),'top1_wrong':int(bad.sum()),'median_first_correct_when_wrong':int(rank[bad].median()),'mean_top64_purity_when_wrong':float(torch.cat(purity)[bad].mean()),'rescued_when_wrong':{str(k):int((rank[bad]<=k).sum()) for k in (5,16,64,200)}}
 a=torch.cat(both)[rank>64];u=a[:,1];v2=a[:,2]
 out[split]['miss64']={'n':len(a),'visual_top64':int(a[:,0].sum()),'visual_64_new':int(u.sum()),'semantic_64_new':int(v2.sum()),'visual_only':int((u&~v2).sum()),'semantic_only':int((~u&v2).sum()),'both':int((u&v2).sum()),'neither':int((~u&~v2).sum())}
 n=len(g)-65;correct=lab.bincount()[truth].cpu().double()[rank>64]-1
 chance=1-torch.stack([1-correct/(n-j) for j in range(64)]).prod(0)
 actual=torch.cat(counts)[rank>64].double()
 out[split]['matched_random']={'expected_hit':float(chance.mean()),'expected_correct_count':float((64*correct/n).mean()),'visual_correct_count':float(actual[:,0].mean()),'semantic_correct_count':float(actual[:,1].mean())}
 hit=actual[:,0]>0
 methods=torch.cat(selected)[rank>64]
 out[split]['selection']={'visual_top1':methods.sum(0)[0].item(),'semantic_top1_on_same_pool':methods.sum(0)[1].item(),'uniform_expected':float(actual[:,0].sum()/64),'available':int(hit.sum()),'n':len(hit)}
print(json.dumps(out))
