"""One query-selected shape clause per fixed public concept."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project

SHAPES=['',' with a round shape',' with a long narrow shape',' with a curved shape',' with a rectangular shape',' with a triangular shape',' with a symmetrical shape',' with a pointed end']

class PublicShapeQuery(FixedTextQuery):
 @torch.inference_mode()
 def __init__(self,source,target,words,encoder,source_prompt='a sketch of a {}.',target_prompt='a photo of a {}.'):
  super().__init__(source,target);self.count=len(words)
  self.shape_source=encoder.encode([source_prompt.format(w).rstrip('.')+a+'.' for w in words for a in SHAPES]).double()
  self.shape_target=encoder.encode([target_prompt.format(w).rstrip('.')+a+'.' for w in words for a in SHAPES]).double()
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
