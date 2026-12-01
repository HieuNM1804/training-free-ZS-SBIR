"""Public-gallery lexical selection with cumulative coverage objectives."""
import torch
@torch.inference_mode()
def cumulative_order(index,budget,pool=2048,objective='probabilistic',epsilon=.1):
 candidates=index.word_order[:min(pool,len(index.source))]
 chunks=[]
 for row in index.gallery_logits.split(256):
  a=(70*row).softmax(1)[:,candidates]
  chunks.append(a/a.amax(1,keepdim=True).clamp_min(1e-20))
 a=torch.cat(chunks);state=torch.zeros(len(a),device=a.device)
 chosen=[];trace=[]
 for step in range(budget):
  if objective=='probabilistic':gain=((1-state[:,None])*a).sum(0)
  elif objective=='log':gain=torch.log1p(a/(epsilon+state[:,None])).sum(0)
  elif objective=='capped':gain=(state[:,None]+a).clamp_max(1).sum(0)-state.clamp_max(1).sum()
  else:raise ValueError(objective)
  if chosen:gain[chosen]=-torch.inf
  j=int(gain.argmax());chosen.append(j);trace.append(float(gain[j]))
  state=state+(1-state)*a[:,j] if objective=='probabilistic' else state+a[:,j]
 assert len(set(chosen))==budget
 return candidates[torch.tensor(chosen,device=a.device)],{'objective':objective,'epsilon':epsilon,'marginal_gains':trace,'pool':len(candidates),'gallery_count':len(a)}
