"""One source synonym selected by public text discrimination, never by images."""
import torch
from strict_alias_index import public_aliases

@torch.inference_mode()
def choose_public_source(words,encoder,source_prompt,target_prompt):
 groups=public_aliases(words);lengths=[len(g) for g in groups]
 names=[w for group in groups for w in group]
 source=encoder.encode([source_prompt.format(w) for w in names])
 photo=encoder.encode([target_prompt.format(w) for w in names])
 owners=torch.repeat_interleave(torch.arange(len(words),device='cuda'),torch.tensor(lengths,device='cuda'))
 chosen=[];records=[];start=0
 for c,group in enumerate(groups):
  bank=source[start:start+len(group)];scores=photo@bank.T
  order=scores.argsort(0,descending=True)
  hits=(owners[order]==c).double()
  ranks=torch.arange(1,len(photo)+1,device='cuda',dtype=torch.float64)[:,None]
  ap=((hits.cumsum(0)/ranks)*hits).sum(0)/len(group)
  choice=int(ap.argmax());chosen.append(bank[choice])
  records.append({'word':words[c],'chosen':group[choice],'public_text_AP':ap.cpu().tolist(),'candidates':group})
  start+=len(group)
 return torch.stack(chosen),records
