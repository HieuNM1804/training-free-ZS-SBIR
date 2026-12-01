"""Fixed public hierarchical text decoding; no gallery population inputs."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project
from public_tree import public_tree

class FixedTreeQuery(FixedTextQuery):
 @torch.inference_mode()
 def __init__(self,source,target,words,encoder):
  super().__init__(source,target)
  nodes,groups,paths=public_tree(words)
  self.nodes=nodes;self.groups=[torch.tensor(g,device='cuda') for g in groups]
  self.leaf_nodes=torch.tensor([i for i,n in enumerate(nodes) if n['type']=='leaf'],device='cuda')
  self.leaf_ids=torch.tensor([n['key'] for n in nodes if n['type']=='leaf'],device='cuda')
  self.internal=torch.tensor([i for i,n in enumerate(nodes) if n['type']=='node'],device='cuda')
  self.bank=encoder.encode(['a sketch of a '+nodes[i]['word']+'.' for i in self.internal.tolist()]).double()
  self.paths=[]
  for length in sorted(set(map(len,paths))):
   ids=[i for i,p in enumerate(paths) if len(p)==length]
   self.paths.append((torch.tensor(ids,device='cuda'),torch.tensor([paths[i] for i in ids],device='cuda')))

 @torch.inference_mode()
 def score(self,query,photo_evidence,k=16):
  if not len(query):return query.new_empty((0,len(photo_evidence)))
  raw=project(query,self.source);logits=query.new_zeros((len(query),len(self.nodes)))
  logits[:,self.leaf_nodes]=100*raw[:,self.leaf_ids]
  logits[:,self.internal]=100*project(query,self.bank)
  conditional=torch.zeros_like(logits)
  for group in self.groups:conditional[:,group]=logits[:,group].log_softmax(1)
  probs=torch.zeros_like(raw)
  for ids,path in self.paths:probs[:,ids]=conditional[:,path].sum(-1)
  assert float(probs.logsumexp(1).abs().max())<1e-5
  values,ids=probs.topk(k,dim=1);prior=values-values[:,:1];rows=[]
  for lo in range(0,len(query),16):
   table=photo_evidence[:,ids[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)
