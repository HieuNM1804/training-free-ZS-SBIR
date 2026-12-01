"""Each query defines its text hypotheses; each candidate is scored independently."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project

class ConditionalTextQuery(FixedTextQuery):
 @torch.inference_mode()
 def encode_photos(self,photos):return 100*project(photos,self.target)

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  if not len(queries):return queries.new_empty((0,len(photo_evidence)))
  values,ids=project(queries,self.source).topk(k,dim=1)
  prior=100*(values-values[:,:1]);rows=[]
  for lo in range(0,len(queries),16):
   table=photo_evidence[:,ids[lo:lo+16]].permute(1,0,2)
   evidence=table.log_softmax(2)
   rows.append((evidence+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)
