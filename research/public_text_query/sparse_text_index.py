"""SpLiCE-inspired per-query inference; fixed dictionary, no gradient or fitting."""
import copy,torch
from torch.nn.functional import normalize

class SparseTextRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,penalty,alignment,steps=512,calibrate=False):
  core=method.retrieval
  while not hasattr(core,'index'):
   core=core.retrieval if hasattr(core,'retrieval') else core.core
  self.core=copy.copy(core);self.core.index=copy.copy(core.index)
  dictionary=core.index.source.double()
  self.center=gallery.double().mean(0) if alignment=='centered' else torch.zeros_like(dictionary[0])
  if alignment=='centered':dictionary=dictionary-dictionary.mean(0)
  self.dictionary=normalize(dictionary,dim=1)
  self.inverse=torch.linalg.inv(self.dictionary@self.dictionary.T+torch.eye(len(dictionary),device=dictionary.device,dtype=dictionary.dtype))
  self.penalty=penalty;self.steps=steps;self.last_checks={}
  self.correction=core.index.query_bias.double() if calibrate else torch.zeros(len(dictionary),device=dictionary.device,dtype=dictionary.dtype)
  self.core.index.project=self.project
  self.metadata={'prior_art':'SpLiCE-inspired','penalty':penalty,'alignment':alignment,'fixed_steps':steps,'calibrated_evidence':calibrate,'base':method.metadata}

 @torch.inference_mode()
 def coefficients(self,query):
  result=[];primal=[];dual_residual=[]
  for part in query.split(128):
   block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
   block[:len(part)]=normalize(part.double()-self.center,dim=1)
   rhs=block@self.dictionary.T+self.correction;z=torch.zeros_like(rhs);u=torch.zeros_like(rhs)
   for _ in range(self.steps):
    x=(rhs+z-u)@self.inverse;old=z;z=(x+u-self.penalty).clamp_min(0);u=u+x-z
   result.append(z[:len(part)]);primal.append((x-z)[:len(part)].abs().amax());dual_residual.append((z-old)[:len(part)].abs().amax())
  z=torch.cat(result)
  self.last_checks={'primal_residual_max':float(torch.stack(primal).amax()),'dual_residual_max':float(torch.stack(dual_residual).amax()),'empty_queries':int((z.sum(1)==0).sum()),'mean_active_atoms':float((z>1e-6).double().sum(1).mean())}
  return z

 @torch.inference_mode()
 def project(self,query):
  z=self.coefficients(query);p=z/z.sum(1,keepdim=True).clamp_min(1e-30)
  return (p.clamp_min(1e-12).log()/100).float()

 @torch.inference_mode()
 def score(self,query):return self.core.score(query)
