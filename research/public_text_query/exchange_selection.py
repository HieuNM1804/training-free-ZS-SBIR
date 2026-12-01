"""Improve a public-word coverage set by deterministic gallery-only exchanges."""
import torch
from coverage_scale import coverage_order
@torch.inference_mode()
def exchange_order(index,budget,pool=2048,passes=2):
 initial,trace=coverage_order(index,budget=budget,pool=pool,temperature_scale=70.)
 candidates=index.word_order[:min(pool,len(index.source))]
 positions={int(v):i for i,v in enumerate(candidates.tolist())}
 chosen=[positions[int(v)] for v in initial.tolist()]
 rows=[]
 for row in index.gallery_logits.split(256):
  p=(70*row).softmax(1)[:,candidates]
  rows.append(p/p.amax(1,keepdim=True).clamp_min(1e-20))
 affinity=torch.cat(rows);history=[]
 for iteration in range(passes):
  changes=0
  for slot in range(budget):
   values,owners=affinity[:,chosen].topk(2,dim=1)
   without=torch.where(owners[:,0]==slot,values[:,1],values[:,0])
   gains=(affinity-without[:,None]).clamp_min(0).sum(0)
   gains[chosen]=-torch.inf
   candidate=int(gains.argmax());loss=(values[:,0]-without).sum()
   predicted=float(gains[candidate]-loss)
   if predicted>1e-3:
    before=float(values[:,0].sum());old=chosen[slot];chosen[slot]=candidate
    after=float(affinity[:,chosen].amax(1).sum())
    assert after>=before-1e-3
    history.append({'pass':iteration,'slot':slot,'removed':int(candidates[old]),'added':int(candidates[candidate]),'before':before,'after':after,'predicted_gain':predicted});changes+=1
  if not changes:break
 assert len(set(chosen))==budget
 return candidates[torch.tensor(chosen,device=candidates.device)],{'initial':trace,'swaps':history,'passes':passes,'pool':len(candidates)}
