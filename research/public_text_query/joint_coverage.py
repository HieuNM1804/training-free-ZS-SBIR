"""Gallery-only public vocabulary requiring cross-prompt evidence."""
import torch
@torch.inference_mode()
def joint_coverage(index,gallery,budget,pool=2048,mode='minimum'):
 ids=index.word_order[:min(pool,len(index.source))]
 chunks=[]
 for lo in range(0,len(gallery),256):
  a=(70*index.gallery_logits[lo:lo+256]).softmax(1)[:,ids]
  b=(70*(gallery[lo:lo+256]@index.source.T)).softmax(1)[:,ids]
  a=a/a.amax(1,keepdim=True).clamp_min(1e-20)
  b=b/b.amax(1,keepdim=True).clamp_min(1e-20)
  if mode=='minimum':score=torch.minimum(a,b)
  elif mode=='product':score=a*b
  elif mode=='photo':score=a
  else:raise ValueError(mode)
  chunks.append(score)
 affinity=torch.cat(chunks);covered=torch.zeros(len(gallery),device=gallery.device)
 chosen=[];gains=[]
 for _ in range(budget):
  gain=(affinity-covered[:,None]).clamp_min(0).sum(0)
  if chosen:gain[chosen]=-torch.inf
  j=int(gain.argmax());chosen.append(j);gains.append(float(gain[j]));covered=torch.maximum(covered,affinity[:,j])
 return ids[torch.tensor(chosen,device=gallery.device)],{'mode':mode,'gains':gains,'pool':len(ids),'gallery_count':len(gallery)}
