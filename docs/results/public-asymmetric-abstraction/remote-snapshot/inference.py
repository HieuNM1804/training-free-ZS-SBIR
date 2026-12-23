"""Inference only. Accepts image features and fixed public text banks, never labels."""
import torch
class PublicTextIndex:
 @torch.inference_mode()
 def __init__(self,gallery,source_bank,target_bank):
  assert source_bank.shape==target_bank.shape
  self.source=source_bank
  self.gallery_logits=gallery@target_bank.T
  self.word_mass=(100*self.gallery_logits).softmax(1).mean(0)
  self.word_order=self.word_mass.argsort(descending=True)
 @torch.inference_mode()
 def configure(self,size=None,indices=None):
  if indices is None:indices=self.word_order[:size] if size is not None else torch.arange(len(self.source),device=self.source.device)
  source=self.source[indices]
  scores=self.gallery_logits[:,indices]
  return PublicTextQuery(source,scores,indices)
class PublicTextQuery:
 def __init__(self,source,scores,indices):self.source=source;self.scores=scores;self.indices=indices
 @torch.inference_mode()
 def select(self,query):return (query@self.source.T).argmax(1)
 @torch.inference_mode()
 def table(self,mode):
  if mode=='raw':return self.scores
  if mode=='margin':
   top=self.scores.topk(2,dim=1);result=self.scores-top.values[:,:1]
   result.scatter_(1,top.indices[:,:1],top.values[:,:1]-top.values[:,1:2]);return result
  result=100*self.scores;result-=torch.logsumexp(result,dim=1,keepdim=True);return result
 @torch.inference_mode()
 def score(self,query,mode):return self.table(mode)[:,self.select(query)].T