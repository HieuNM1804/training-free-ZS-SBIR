"""Fixed text covariance preconditioning with an isotropic trace ridge."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project

class TextWhitenedQuery(FixedTextQuery):
 @torch.inference_mode()
 def __init__(self,source,target):
  super().__init__(source,target)
  bank=torch.cat([source,target]).double().cpu()
  covariance=bank.T@bank/len(bank)
  ridge=covariance.trace()/covariance.shape[0]
  values,vectors=torch.linalg.eigh(covariance)
  self.transform=((vectors*(values.clamp_min(0)+ridge).rsqrt())@vectors.T).cuda()
  self.source=torch.nn.functional.normalize(source.double()@self.transform,dim=1)
  self.target=torch.nn.functional.normalize(target.double()@self.transform,dim=1)

 @torch.inference_mode()
 def map_image(self,features):
  transformed=project(features,self.transform.T)
  rows=[]
  for part in transformed.split(128):
   block=part.new_zeros((128,512),dtype=torch.float64);block[:len(part)]=part.double()
   rows.append(torch.nn.functional.normalize(block,dim=1).float()[:len(part)])
  return torch.cat(rows)

 @torch.inference_mode()
 def encode_photos(self,photos):
  return super().encode_photos(self.map_image(photos))

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  return super().score(self.map_image(queries),photo_evidence,k)
