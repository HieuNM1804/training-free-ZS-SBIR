"""Joint noun and shape inversion of a single query using fixed text banks."""
import torch
from strict_shape import PublicShapeQuery,SHAPES
from lean_projection import project

class JointPublicShapeQuery(PublicShapeQuery):
 @torch.inference_mode()
 def score(self,query,photo_evidence,k=16):
  if not len(query):return query.new_empty((0,len(photo_evidence)))
  raw=project(query,self.shape_source).reshape(len(query),self.count,len(SHAPES))
  concept,choice=raw.max(2)
  values,ids=concept.topk(k,dim=1);choices=choice.gather(1,ids)
  prior=100*(values-values[:,:1]);rows=[]
  for lo in range(0,len(query),16):
   table=photo_evidence[:,ids[lo:lo+16],choices[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)
