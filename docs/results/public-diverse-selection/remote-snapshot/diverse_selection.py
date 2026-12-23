"""Greedy determinant selection over public word responses to the fixed gallery."""
import torch
@torch.inference_mode()
def diverse_order(index,budget,pool=2048,quality_power=.25,scale=70.):
 ids=index.word_order[:min(pool,len(index.source))]
 responses=[]
 for row in index.gallery_logits.split(256):
  p=(scale*row).softmax(1)[:,ids]
  responses.append(p/p.amax(1,keepdim=True).clamp_min(1e-20))
 response=torch.cat(responses)
 quality=response.mean(0).clamp_min(1e-12).pow(quality_power)
 normalized=response/response.norm(dim=0,keepdim=True).clamp_min(1e-12)
 kernel=(normalized.T@normalized)*quality[:,None]*quality[None,:]
 diagonal=kernel.diag().clone();factor=torch.zeros((budget,len(ids)),device=kernel.device)
 selected=[];gains=[]
 for step in range(min(budget,len(ids))):
  j=int(diagonal.argmax());gain=float(diagonal[j]);gains.append(gain);selected.append(j)
  residual=kernel[j]-(factor[:step,j,None]*factor[:step]).sum(0)
  factor[step]=residual/(diagonal[j].clamp_min(1e-12).sqrt())
  diagonal=(diagonal-factor[step].square()).clamp_min(0);diagonal[selected]=-torch.inf
 assert len(set(selected))==len(selected)
 return ids[torch.tensor(selected,device=ids.device)],{'conditional_variance':gains,'quality_power':quality_power,'pool':len(ids),'gallery_count':len(response),'selection':'greedy determinant of normalized gallery response columns'}
