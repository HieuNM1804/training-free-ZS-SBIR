"""One selected context for each concept under three fixed scoring criteria."""
import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def select(q,bank):
 q=normalize(q.double(),dim=-1)
 a=normalize(bank['original'].double(),dim=-1);b=normalize(bank['removed'].double(),dim=-1)
 owners=bank['owners'];rows={};chosen={}
 for part in q.split(128):
  original=part@a.T;erased=part@b.T;delta=original-erased
  score={k:[] for k in ['original','erased','delta']};context={k:[] for k in score}
  for word in range(601):
   candidates=torch.where(owners==word)[0]
   for key,table in [('original',original),('erased',erased),('delta',delta)]:
    indices=candidates[table[:,candidates].argmax(-1)]
    context[key].append(indices);score[key].append(delta.gather(1,indices[:,None]).squeeze(1))
  for key in score:
   rows.setdefault(key,[]).append(torch.stack(score[key],-1))
   chosen.setdefault(key,[]).append(torch.stack(context[key],-1))
 return {k:torch.cat(v) for k,v in rows.items()},{k:torch.cat(v) for k,v in chosen.items()}
