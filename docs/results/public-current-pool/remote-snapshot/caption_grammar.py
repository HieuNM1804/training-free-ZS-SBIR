"""Public two-clause captions; no target taxonomy or benchmark metadata."""
import torch
from description_index import ATTRIBUTES
from relation_index import relation_phrase

def find_source_choices(metadata):
 if 'source_choices' in metadata:return metadata['source_choices']
 for key in ['retrieval','selection','base']:
  if key in metadata:
   found=find_source_choices(metadata[key])
   if found is not None:return found
 return None

def suffixes(family):
 groups={'shape':ATTRIBUTES[1:8],'parts':ATTRIBUTES[8:20],'view':ATTRIBUTES[20:]}
 left,right=family.split('_')
 values=['']+groups[left]+groups[right]
 for a in groups[left]:
  for b in groups[right]:
   values.append(a+' and'+b[5:] if b.startswith(' with') else a+' and'+b)
 return list(dict.fromkeys(values))

class CaptionGrammarRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,configuration,family):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval
  self.index=core.index;c=configuration.retrieval
  names=core.metadata.get('source_names')
  if names is None:
   choices=find_source_choices(method.metadata)
   assert choices is not None,'Missing public source phrase metadata'
   prefix,suffix=c.source_prompt.split('{}')
   names=[r['selected'][len(prefix):-len(suffix)] for r in choices]
  self.suffixes=suffixes(family);self.count=len(names)
  source=[c.source_prompt.format(w).rstrip('.')+a+'.' for w in names for a in self.suffixes]
  target_names=[relation_phrase(w,configuration.relation_depth,configuration.relation_style) for w in self.index.words]
  target=[c.target_prompt.format(w).rstrip('.')+a+'.' for w in target_names for a in self.suffixes]
  self.source=encoder.encode(source).reshape(self.count,len(self.suffixes),-1);self.source[:,0]=self.index.source
  bank=encoder.encode(target)
  self.table=(gallery@bank.T).reshape(len(gallery),self.count,len(self.suffixes))
  self.table.mul_(c.photo_scale)
  for block in self.table.split(256):block.sub_(torch.logsumexp(block,1,keepdim=True))
  self.table[:,:,0]=self.index.photo_evidence
  self.metadata={'family':family,'suffixes':self.suffixes,'source_names':names,'target_names':target_names}

 @torch.inference_mode()
 def score(self,query):
  values=[]
  for part in query.split(128):
   block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64);block[:len(part)]=part.double()
   values.append((block@self.source.flatten(0,1).double().T)[:len(part)].float())
  desc=torch.cat(values).reshape(len(query),self.count,-1).argmax(2)
  prior,ids=self.index.project(query).topk(self.index.hypotheses,dim=1)
  prior=100*self.index.query_prior*(prior-prior[:,:1]);desc=desc.gather(1,ids);result=[]
  for start in range(0,len(query),16):
   evidence=self.table[:,ids[start:start+16],desc[start:start+16]].permute(1,0,2)
   result.append((evidence+prior[start:start+16,None,:]).amax(2))
  return torch.cat(result)
