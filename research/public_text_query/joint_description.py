"""Maximum-evidence text paths with joint concept and descriptor decoding."""
import torch
from hypotheses import maximum_text_evidence

class JointDescriptionRetrieval:
 @torch.inference_mode()
 def __init__(self,described,family,hypotheses,query_prior):
  self.base=described;self.family=family
  self.hypotheses=hypotheses;self.query_prior=query_prior
  allowed={'identity':[0],'shape':list(range(8)),'all':list(range(24))}[family]
  self.source=described.source[:,allowed].flatten(0,1)
  self.table=described.table[:,:,allowed].flatten(1,2)
  self.bias=described.index.query_bias.repeat_interleave(len(allowed))
  self.metadata={'family':family,'hypotheses':hypotheses,'query_prior':query_prior,'allowed':allowed,'base':described.metadata}

 @torch.inference_mode()
 def score(self,query):
  chunks=[]
  for part in query.split(128):
   padded=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
   padded[:len(part)]=part.double()
   chunks.append((padded@self.source.double().T)[:len(part)].float()+self.bias)
  return maximum_text_evidence(torch.cat(chunks),self.table,self.hypotheses,self.query_prior)
