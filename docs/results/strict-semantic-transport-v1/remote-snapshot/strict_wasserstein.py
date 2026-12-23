"""Exact transport on a fixed public tree with unit edge lengths."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project
from public_tree import public_tree

class PublicTreeTransport(FixedTextQuery):
 @torch.inference_mode()
 def __init__(self,source,target,words):
  super().__init__(source,target)
  nodes,groups,paths=public_tree(words)
  incidence=torch.zeros((len(nodes),len(words)),device=source.device,dtype=torch.float64)
  for word,path in enumerate(paths):incidence[path,word]=1
  self.incidence=incidence
  self.metadata={'nodes':len(nodes),'leaves':len(words),'edge_length':1,'metric':'tree_W1','source_temperature_scale':100,'photo_temperature_scale':100}

 @torch.inference_mode()
 def embed(self,features,bank):
  probabilities=(100*project(features,bank)).softmax(1)
  return project(probabilities,self.incidence)

 @torch.inference_mode()
 def encode_photos(self,photos):return self.embed(photos,self.target)

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  if not len(queries):return queries.new_empty((0,len(photo_evidence)))
  source_mass=self.embed(queries,self.source)
  return -torch.cdist(source_mass,photo_evidence,p=1)
