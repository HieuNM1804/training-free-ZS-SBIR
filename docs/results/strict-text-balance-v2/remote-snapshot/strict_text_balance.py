"""Fixed cross-prompt lexical normalization; no image population statistics."""
import math,torch
from strict_text_index import FixedTextQuery
from lean_projection import project

class LexicalBalancedQuery(FixedTextQuery):
 @torch.inference_mode()
 def __init__(self,source,target):
  super().__init__(source,target)
  cross=(100*(target.double()@source.double().T)).float()
  self.source_offset=(cross.logsumexp(0)-math.log(len(source)))/100
  self.target_offset=cross.logsumexp(1)-math.log(len(source))

 @torch.inference_mode()
 def encode_photos(self,photos):
  return (100*project(photos,self.target)-self.target_offset).log_softmax(1)

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  if not len(queries):return queries.new_empty((0,len(photo_evidence)))
  values,ids=(project(queries,self.source)-self.source_offset).topk(k,dim=1)
  prior=100*(values-values[:,:1]);rows=[]
  for lo in range(0,len(queries),16):
   table=photo_evidence[:,ids[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)
