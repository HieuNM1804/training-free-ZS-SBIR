"""Fixed nuisance projection defined by a synthetic blank image only."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project

class BlankProjectedQuery(FixedTextQuery):
 @torch.inference_mode()
 def __init__(self,source,target,encoder):
  mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
  std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
  blank=torch.nn.functional.normalize(encoder.model.encode_image((torch.ones((1,3,224,224),device='cuda')-mean)/std).float(),dim=1)
  self.blank=blank.double()
  super().__init__(self.project_out(source),target)

 @torch.inference_mode()
 def project_out(self,features):
  rows=[]
  for part in features.split(128):
   block=part.new_zeros((128,512),dtype=torch.float64);block[:len(part)]=part.double()
   residual=block-(block@self.blank.T)*self.blank
   rows.append(torch.nn.functional.normalize(residual,dim=1).float()[:len(part)])
  return torch.cat(rows)

 @torch.inference_mode()
 def score(self,query,photo_evidence,k=16):
  if not len(query):return query.new_empty((0,len(photo_evidence)))
  return super().score(self.project_out(query),photo_evidence,k)
