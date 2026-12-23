"""Source calibration with one fixed synthetic white image, never gallery images."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project

class BlankCalibratedQuery(FixedTextQuery):
 @torch.inference_mode()
 def __init__(self,source,target,encoder):
  super().__init__(source,target)
  mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
  std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
  pixels=(torch.ones((1,3,224,224),device='cuda')-mean)/std
  blank=torch.nn.functional.normalize(encoder.model.encode_image(pixels).float(),dim=1)
  self.offset=project(blank,self.source)

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  if not len(queries):return queries.new_empty((0,len(photo_evidence)))
  values,ids=(project(queries,self.source)-self.offset).topk(k,dim=1)
  prior=100*(values-values[:,:1]);rows=[]
  for lo in range(0,len(queries),16):
   table=photo_evidence[:,ids[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)
