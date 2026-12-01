"""Independent text-conditioned spherical transport, without population estimates."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project

class TextRotationQuery(FixedTextQuery):
 def __init__(self,source,target):
  super().__init__(source,target)
  self.cosine=(self.source*self.target).sum(1).clamp(-1,1)
  self.sine=(1-self.cosine.square()).clamp_min(1e-12).sqrt()
  self.tangent=(self.target-self.cosine[:,None]*self.source)/self.sine[:,None]

 @torch.inference_mode()
 def encode_photos(self,photos):
  return torch.cat([photos,project(photos,self.source),project(photos,self.tangent)],dim=1)

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  if not len(queries):return queries.new_empty((0,len(photo_evidence)))
  n=len(self.source);g=photo_evidence[:,:512]
  gs=photo_evidence[:,512:512+n];gu=photo_evidence[:,512+n:]
  raw=project(queries,self.source);values,ids=raw.topk(k,dim=1)
  prior=values-values[:,:1];qu=project(queries,self.tangent).gather(1,ids)
  c=self.cosine[ids].float();s=self.sine[ids].float()
  a=(c-1)*values-s*qu;b=s*values+(c-1)*qu
  visual=project(queries,g.double());rows=[]
  for lo in range(0,len(queries),16):
   ix=ids[lo:lo+16]
   shifted=visual[lo:lo+16,:,None]+a[lo:lo+16,None,:]*gs[:,ix].permute(1,0,2)+b[lo:lo+16,None,:]*gu[:,ix].permute(1,0,2)
   rows.append((100*(shifted+prior[lo:lo+16,None,:])).amax(2))
  return torch.cat(rows)
