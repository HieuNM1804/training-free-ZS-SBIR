"""Dictionary compression using public text alone; no image input exists."""
import torch

@torch.inference_mode()
def select_text_cover(source,target,budget=128):
 assert source.shape==target.shape and budget<=len(source)
 # Both endpoints are public sentences, never gallery or sketch embeddings.
 similarity=torch.minimum(source.double()@source.double().T,target.double()@target.double().T)
 affinity=torch.exp(70*(similarity-similarity.amax(1,keepdim=True)))
 covered=torch.zeros(len(source),device=source.device,dtype=torch.float64)
 selected=[];gains=[]
 for _ in range(budget):
  gain=(affinity-covered[:,None]).clamp_min(0).sum(0)
  if selected:gain[selected]=-torch.inf
  i=int(gain.argmax());selected.append(i);gains.append(float(gain[i]))
  covered=torch.maximum(covered,affinity[:,i])
 return torch.tensor(selected,device=source.device),{'budget':budget,'gain':gains,'uses_images':False}
