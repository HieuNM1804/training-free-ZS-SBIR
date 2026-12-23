"""One query-selected shape clause per fixed public concept."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project

SHAPES=['',' with a handle',' with wheels',' with wings',' with a tail',' with long legs',' with short legs',' with a long neck',' with a large head',' with branches',' with leaves',' with a flat surface',' with several openings']

class PublicShapeQuery(FixedTextQuery):
 @torch.inference_mode()
 def __init__(self,source,target,words,encoder):
  super().__init__(source,target);self.count=len(words)
  self.shape_source=encoder.encode(['a sketch of a '+w+a+'.' for w in words for a in SHAPES]).double()
  self.shape_target=encoder.encode(['a photo of a '+w+a+'.' for w in words for a in SHAPES]).double()
  self.shape_source[::len(SHAPES)]=self.source
  self.shape_target[::len(SHAPES)]=self.target

 @torch.inference_mode()
 def encode_photos(self,photos):
  raw=100*project(photos,self.shape_target).reshape(len(photos),self.count,len(SHAPES))
  return raw.log_softmax(1)

 @torch.inference_mode()
 def score(self,query,photo_evidence,k=16):
  if not len(query):return query.new_empty((0,len(photo_evidence)))
  values,ids=project(query,self.source).topk(k,dim=1)
  choices=project(query,self.shape_source).reshape(len(query),self.count,len(SHAPES)).argmax(2).gather(1,ids)
  prior=100*(values-values[:,:1]);rows=[]
  for lo in range(0,len(query),16):
   table=photo_evidence[:,ids[lo:lo+16],choices[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)
