"""Conditional text decoding along a fixed public WordNet tree."""
import copy,torch
from public_tree import public_tree

class TreeTextRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,depth=None):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval if hasattr(core,'retrieval') else core.core
  self.core=copy.copy(core);self.core.index=copy.copy(core.index)
  self.original_project=core.index.project
  nodes,self.groups,self.paths=public_tree(core.index.words,depth)
  self.leaves=[(i,n['key']) for i,n in enumerate(nodes) if n['type']=='leaf']
  self.internal=[i for i,n in enumerate(nodes) if n['type']=='node']
  self.node_count=len(nodes);c=config.retrieval
  if self.internal:
   names=[nodes[i]['word'] for i in self.internal]
   self.source=encoder.encode([c.source_prompt.format(w) for w in names])
   center=(gallery@self.source.T).median(0).values
   self.bias=-c.correction_strength*(center-center.mean())
  else:self.source=None
  self.core.index.project=self.project
  self.metadata={'nodes':nodes,'groups':self.groups,'leaf_paths':self.paths,'depth':depth,'base':method.metadata}
  self.last_checks={}

 @torch.inference_mode()
 def project(self,query):
  logits=torch.zeros((len(query),self.node_count),device=query.device)
  native=self.original_project(query)
  for node,leaf in self.leaves:logits[:,node]=100*native[:,leaf]
  if self.internal:
   rows=[]
   for part in query.split(128):
    block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
    block[:len(part)]=part.double()
    rows.append((block@self.source.double().T)[:len(part)].float()+self.bias)
   logits[:,self.internal]=100*torch.cat(rows)
  conditional=torch.zeros_like(logits)
  for group in self.groups:conditional[:,group]=logits[:,group].log_softmax(1)
  leaf_probability=torch.stack([conditional[:,path].sum(1) for path in self.paths],dim=1)
  error=float(leaf_probability.logsumexp(1).abs().max())
  assert error<3e-6
  self.last_checks={'leaf_probability_normalization_error':error,'nodes':self.node_count,'internal_nodes':len(self.internal)}
  return leaf_probability/100

 @torch.inference_mode()
 def score(self,query):return self.core.score(query)
