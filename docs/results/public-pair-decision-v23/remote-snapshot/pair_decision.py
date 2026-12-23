"""Frozen two-candidate text decisions; diagnostic negation and order controls."""
import torch
from lean_projection import project,project_tree

class PairDecision:
 @torch.inference_mode()
 def __init__(self,index,names,encoder,connector):
  self.state=index.state;self.connector=connector;n=len(names)
  assert n==len(self.state['source'])
  texts=['a sketch of a '+a+connector+'a '+b+'.' for a in names for b in names]
  before=encoder.truncated;self.bank=encoder.encode(texts).double()
  self.truncated=encoder.truncated-before;self.mode='pair'
  self.metadata={'connector':connector,'sentences':texts,'truncated':self.truncated}

 @torch.inference_mode()
 def decide(self,query):
  s=self.state;n=len(s['source']);native=project(query,s['source'],s['bias'])
  if s['tree'] is not None:native=project_tree(query,native,s['tree'])
  ids=native.topk(2,dim=1).indices
  if self.mode=='native_top1':return ids[:,0]
  all_scores=project(query,self.bank)
  ab=all_scores.gather(1,(ids[:,0]*n+ids[:,1])[:,None]).flatten()
  ba=all_scores.gather(1,(ids[:,1]*n+ids[:,0])[:,None]).flatten()
  return torch.where(ab>=ba,ids[:,0],ids[:,1])

 @torch.inference_mode()
 def score(self,query):
  s=self.state;desc=s['descriptors']
  if not len(query):return query.new_empty((0,len(s['photo'])))
  ids=self.decide(query)
  if desc is None:return s['photo'][:,ids].T
  raw=project(query,desc['source']).reshape(len(query),len(s['source']),desc['count'])
  choices=raw.argmax(2).gather(1,ids[:,None]).flatten()
  return desc['photo'][:,ids,choices].T
