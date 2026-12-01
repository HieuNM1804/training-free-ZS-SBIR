"""Per-query public vocabulary expansion with a fixed gallery text context."""
import torch
from lexical_filter import public_lexical_indices

class QueryVocabularyRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,words,encoder,config):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval if hasattr(core,'retrieval') else core.core
  c=config.retrieval
  eligible=public_lexical_indices(words,c.lexical_filter)
  self.words=[words[i] for i in eligible];lookup={w:i for i,w in enumerate(self.words)}
  self.context=torch.tensor([lookup[w] for w in core.index.words],device=gallery.device)
  self.source=encoder.encode([c.source_prompt.format(w) for w in self.words])
  self.source[self.context]=core.index.source
  target=encoder.encode([c.target_prompt.format(w) for w in self.words])
  self.photo=gallery@target.T;self.photo.mul_(c.photo_scale)
  center=[]
  for columns in self.source.split(256):center.append((gallery@columns.T).median(0).values)
  center=torch.cat(center);self.bias=-c.correction_strength*(center-center.mean())
  self.extra=0;self.hypotheses=c.hypotheses;self.prior=c.query_prior
  self.metadata={'public_words':self.words,'fixed_context':core.index.words,'query_independent':True,'source_correction':'gallery_source_median','photo_scale':c.photo_scale}
 @torch.inference_mode()
 def project(self,query):
  result=[]
  for part in query.split(128):
   block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64);block[:len(part)]=part.double()
   result.append((block@self.source.double().T)[:len(part)].float()+self.bias)
  return torch.cat(result)
 @torch.inference_mode()
 def score_projected(self,projected):
  nominations=projected.clone();nominations[:,self.context]=-torch.inf
  extras=nominations.topk(self.extra,dim=1).indices
  ids=torch.cat([self.context.expand(len(projected),-1),extras],1)
  values=projected.gather(1,ids);k=min(self.hypotheses,ids.shape[1])
  prior,columns=values.topk(k,dim=1);prior=100*self.prior*(prior-prior[:,:1])
  result=[]
  for lo in range(0,len(projected),4):
   evidence=self.photo[:,ids[lo:lo+4]].permute(1,0,2).log_softmax(2)
   selected=evidence.gather(2,columns[lo:lo+4,None].expand(-1,evidence.shape[1],-1))
   result.append((selected+prior[lo:lo+4,None]).amax(2))
  return torch.cat(result)
 @torch.inference_mode()
 def score(self,query):return self.score_projected(self.project(query))
