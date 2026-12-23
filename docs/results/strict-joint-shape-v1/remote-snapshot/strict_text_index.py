"""Fixed public text hypotheses; scores depend on one sketch and one photo only."""
import torch
from lean_projection import project

class FixedTextQuery:
 def __init__(self,source,target):
  assert source.shape==target.shape and source.shape[1]==512
  self.source=source.double();self.target=target.double()

 @torch.inference_mode()
 def encode_photos(self,photos):
  raw=100*project(photos,self.target)
  return raw.log_softmax(1)

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  if not len(queries):return queries.new_empty((0,len(photo_evidence)))
  values,ids=project(queries,self.source).topk(k,dim=1)
  prior=100*(values-values[:,:1]);rows=[]
  for lo in range(0,len(queries),16):
   table=photo_evidence[:,ids[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)
