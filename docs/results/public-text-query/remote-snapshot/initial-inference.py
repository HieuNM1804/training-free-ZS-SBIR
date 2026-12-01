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
  top=scores.topk(2,dim=1)
  rival=top.values[:,:1].expand_as(scores).clone()
  rival.scatter_(1,top.indices[:,:1],top.values[:,1:2])
  return PublicTextQuery(source,{'raw':scores,'margin':scores-rival,'soft':100*scores-torch.logsumexp(100*scores,dim=1,keepdim=True)},indices)
class PublicTextQuery:
 def __init__(self,source,tables,indices):self.source=source;self.tables=tables;self.indices=indices
 @torch.inference_mode()
 def select(self,query):return (query@self.source.T).argmax(1)
 @torch.inference_mode()
 def score(self,query,mode):return self.tables[mode][:,self.select(query)].T
