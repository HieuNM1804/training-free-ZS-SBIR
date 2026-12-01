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
  device=gallery.device
  self.leaf_nodes=torch.tensor([i for i,_ in self.leaves],device=device)
  self.leaf_ids=torch.tensor([i for _,i in self.leaves],device=device)
  self.group_batches=[torch.tensor([g for g in self.groups if len(g)==n],device=device) for n in sorted(set(map(len,self.groups)))]
  self.path_batches=[(torch.tensor([i for i,p in enumerate(self.paths) if len(p)==n],device=device),torch.tensor([p for p in self.paths if len(p)==n],device=device)) for n in sorted(set(map(len,self.paths)))]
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
  logits[:,self.leaf_nodes]=100*native[:,self.leaf_ids]
  if self.internal:
   rows=[]
   for part in query.split(128):
    block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
    block[:len(part)]=part.double()
    rows.append((block@self.source.double().T)[:len(part)].float()+self.bias)
   logits[:,self.internal]=100*torch.cat(rows)
  conditional=torch.zeros_like(logits)
  for groups in self.group_batches:conditional[:,groups]=logits[:,groups].log_softmax(-1)
  leaf_probability=torch.zeros_like(native)
  for ids,paths in self.path_batches:leaf_probability[:,ids]=conditional[:,paths].sum(-1)
  error=float(leaf_probability.logsumexp(1).abs().max())
  assert error<3e-6
  self.last_checks={'leaf_probability_normalization_error':error,'nodes':self.node_count,'internal_nodes':len(self.internal)}
  return leaf_probability/100

 @torch.inference_mode()
 def score(self,query):return self.core.score(query)
