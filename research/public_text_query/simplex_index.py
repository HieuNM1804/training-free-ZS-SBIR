"""Fixed dictionary decoding with nonnegative coefficients summing to one."""
import copy,torch

@torch.inference_mode()
def simplex_projection(values):
 ordered=values.sort(1,descending=True).values
 offset=ordered.cumsum(1)-1
 ranks=torch.arange(1,values.shape[1]+1,device=values.device,dtype=values.dtype)
 active=(ordered-offset/ranks>0).sum(1).clamp_min(1)
 threshold=offset.gather(1,(active-1)[:,None])/active[:,None]
 return (values-threshold).clamp_min(0)

class SimplexTextRetrieval:
 @torch.inference_mode()
 def __init__(self,method,regularization=0.,calibrate=True,steps=384):
  core=method.retrieval
  while not hasattr(core,'index'):
   core=core.retrieval if hasattr(core,'retrieval') else core.core
  self.core=copy.copy(core);self.core.index=copy.copy(core.index)
  self.dictionary=core.index.source.double()
  eye=torch.eye(len(self.dictionary),device=self.dictionary.device,dtype=torch.float64)
  self.inverse=torch.linalg.inv(self.dictionary@self.dictionary.T+(1+regularization)*eye)
  self.correction=core.index.query_bias.double() if calibrate else torch.zeros_like(core.index.query_bias,dtype=torch.float64)
  self.steps=steps;self.last_checks={};self.core.index.project=self.project
  self.metadata={'regularization':regularization,'calibrate':calibrate,'steps':steps,'base':method.metadata}

 @torch.inference_mode()
 def coefficients(self,query):
  result=[];primal=[];dual_residual=[]
  for part in query.split(128):
   block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
   block[:len(part)]=part.double();rhs=block@self.dictionary.T+self.correction
   z=torch.full_like(rhs,1/len(self.dictionary));u=torch.zeros_like(rhs)
   for _ in range(self.steps):
    x=(rhs+z-u)@self.inverse;old=z;z=simplex_projection(x+u);u=u+x-z
   result.append(z[:len(part)]);primal.append((x-z)[:len(part)].abs().amax());dual_residual.append((z-old)[:len(part)].abs().amax())
  result=torch.cat(result)
  self.last_checks={'sum_error':float((result.sum(1)-1).abs().max()),'minimum':float(result.min()),'primal_max':float(torch.stack(primal).amax()),'dual_max':float(torch.stack(dual_residual).amax()),'mean_active_atoms':float((result>1e-6).double().sum(1).mean())}
  assert self.last_checks['sum_error']<1e-10 and self.last_checks['minimum']>=0
  return result

 @torch.inference_mode()
 def project(self,query):return (self.coefficients(query).clamp_min(1e-12).log()/100).float()
 @torch.inference_mode()
 def score(self,query):return self.core.score(query)
