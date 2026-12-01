"""Independent maximum-evidence decoding across an unrestricted public vocabulary."""
import torch
from hypotheses import maximum_text_evidence
from lexical_filter import public_lexical_indices

class WidePublicRetrieval:
 @torch.inference_mode()
 def __init__(self,gallery,words,source,target,lexical='all',photo_scale=50.):
  ids=torch.tensor(public_lexical_indices(words,lexical),device=gallery.device)
  self.words=[words[i] for i in ids.cpu().tolist()]
  self.source=source[ids]
  self.table=gallery@target[ids].T
  for block in self.table.split(256):
   block.mul_(photo_scale)
   block.sub_(torch.logsumexp(block,1,keepdim=True))
  median=[]
  for columns in self.source.split(256):median.append((gallery@columns.T).median(0).values)
  self.median=torch.cat(median);self.median-=self.median.mean()
  self.hypotheses=16;self.prior=1.;self.bias_strength=0.
  self.metadata={'public_words':self.words,'lexical_filter':lexical,'photo_scale':photo_scale,'query_independent':True,'target_names_used':False}

 @torch.inference_mode()
 def project(self,query):
  values=[]
  for part in query.split(128):
   padded=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
   padded[:len(part)]=part.double()
   values.append((padded@self.source.double().T)[:len(part)].float()-self.bias_strength*self.median)
  return torch.cat(values)

 @torch.inference_mode()
 def score(self,query):
  return maximum_text_evidence(self.project(query),self.table,self.hypotheses,self.prior)
