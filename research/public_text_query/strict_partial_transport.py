"""Unbalanced transport between independent public text distributions."""
import torch
from lean_projection import project

def generalized_kl(x,y):
 return (torch.where(x>0,x*(x.clamp_min(1e-30).log()-y.clamp_min(1e-30).log()),0)-x+y).sum(-1)

@torch.inference_mode()
def transport_cost(a,b,cost,epsilon=.05,source_penalty=.5,target_penalty=.1,steps=100):
 loga=a.clamp_min(1e-30).log();logb=b.clamp_min(1e-30).log()
 logk=loga[:,:,None]+logb[:,None,:]-cost/epsilon
 u=torch.zeros_like(loga);v=torch.zeros_like(logb)
 for _ in range(steps):
  u=source_penalty/(source_penalty+epsilon)*(loga-torch.logsumexp(logk+v[:,None,:],2))
  v=target_penalty/(target_penalty+epsilon)*(logb-torch.logsumexp(logk+u[:,:,None],1))
 plan=(logk+u[:,:,None]+v[:,None,:]).exp()
 reference=a[:,:,None]*b[:,None,:]
 value=(cost*plan).sum((1,2))+epsilon*generalized_kl(plan.flatten(1),reference.flatten(1))
 value+=source_penalty*generalized_kl(plan.sum(2),a)+target_penalty*generalized_kl(plan.sum(1),b)
 return value

class PartialTextTransport:
 @torch.inference_mode()
 def __init__(self,source,target):
  self.source=source.double();self.target=target.double()
  self.cost=(1-(target.double()@target.double().T)).clamp_min(0).float()

 @torch.inference_mode()
 def encode(self,features,bank):
  values,ids=project(features,bank).topk(8,dim=1)
  return ids,(100*values).softmax(1)

 @torch.inference_mode()
 def encode_photos(self,photos):return self.encode(photos,self.target)

 @torch.inference_mode()
 def score(self,query,photo):
  qi,qa=self.encode(query,self.source);gi,gb=photo;output=query.new_empty((len(query),len(gi)))
  for lo in range(0,len(query),8):
   nq=len(qi[lo:lo+8])
   for start in range(0,len(gi),128):
    ng=len(gi[start:start+128])
    a=qa[lo:lo+nq,None,:].expand(-1,ng,-1).reshape(-1,8)
    b=gb[None,start:start+ng,:].expand(nq,-1,-1).reshape(-1,8)
    costs=self.cost[qi[lo:lo+nq,None,:,None],gi[None,start:start+ng,None,:]].reshape(-1,8,8)
    output[lo:lo+nq,start:start+ng]=-transport_cost(a,b,costs).reshape(nq,ng)
  return output
